# SPDX-License-Identifier: MIT
"""PDE-conforming and modal-compressed boxcode acceleration for Sumpy wranglers.

Accelerates the leaf stages (P2M, List 1, and L2P) of
:class:`~volumential.wranglers.sumpy_backend.FPNDSumpyExpansionWrangler` for
2D and 3D Laplace, Helmholtz, Yukawa, Biharmonic, Stokeslet, Stresslet,
Elasticity (Navier--Cauchy), and Brinkmanlet volume potentials — including
single- or multi-kernel axis target/source derivatives and multi-source-kernel
P2M — using Sumpy's ``LinearPDEConformingVolumeTaylor`` expansions:

1. **Separable Chebyshev source encoding** (:math:`O(q^{d+1})`) from the
   :math:`q^d` Gauss--Legendre box grid into ``max`` (default, source-exact),
   ``euclidean`` (:math:`\\ell_2`-ball), or ``total`` modal spaces, computed
   once in P2M and reused across all target kernels in List 1.
2. **Oblique muted-bubble elimination** (optional, default on): strips
   interior vanishing bubbles (:math:`(-\\Delta + \\sigma)(\\Phi^2 w)` for
   second-order PDEs, and double-clamped :math:`\\Delta^2(\\Phi^4 w)` or
   :math:`(-\\Delta)(-\\Delta + \\sigma)(\\Phi^4 w)` for fourth-order PDEs)
   via highest-degree pivots per :math:`2^d` parity sector so smooth low-order
   densities have zero bubble amplitude while exact bubble potentials (and
   their derivatives) are preserved locally inside :math:`u_p`.
3. **Parity-blocked modal P2M**: replaces per-point symbolic P2E with an
   :math:`O(q^{d+1})` 1D transform plus a :math:`2^d`-way block-diagonal modal
   matrix (probed once at unit scale for homogeneous PDEs, or once per active
   source level for parameterized Helmholtz, Yukawa, and Brinkmanlet PDEs).
4. **Conforming-target List 1 + online local particular solution** :math:`u_p`:
   computes an exact :math:`O_h`-symmetric local particular solution (and its
   exact derivatives) via parity-blocked :math:`S_{\\text{lap}}` / Neumann
   series, subtracts it on self boxes, and projects all active List 1 cases
   onto Sumpy's exact undifferentiated ``LinearPDEConformingVolumeTaylor``
   basis :math:`\\mathcal{H}_p`.
5. **Fused L2P + octant-folded parity decode**: adds ``rscale``-scaled Sumpy
   local expansions directly into the List 1 :math:`\\mathcal{H}_p`
   accumulator (zero-flop elementwise add for undifferentiated targets; small
   :math:`2^d`-way parity-blocked modal map for target derivatives), then
   performs a single :math:`2^d`-way octant-folded parity decode and butterfly
   scatter back to the :math:`q^d` leaf nodes.

All heavy kernels are portable Loopy translation units with dedicated CPU and
GPU loop transforms supporting real and complex precisions.
"""

from __future__ import annotations

import logging
import math
import weakref
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import loopy as lp
import numpy as np
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import leggauss

import pyopencl as cl
import pyopencl.array as cla
import pyopencl.tools as cl_tools
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime import (
    gather_leaf_particles,
    resolve_transform_kind,
    tensor_contract_nd,
)
from volumential.wranglers.box_layout import _compute_box_local_ids
from volumential.wranglers.kernel_symmetry import (
    CASE_ENCODING_BIAS_DEFAULT,
    _extract_symmetry_source_direction,
    check_single_table_source_levels,
    get_kernel_scaling_policy,
    scaling_power_and_log_flag,
)
from volumential.wranglers.list1_dispatch import _list1_eval_dtype
from volumential.wranglers.list1_gemm import (
    List1CanonicalCSRPlan,
    build_list1_loopy_plan,
)
from volumential.wranglers.table_data import _table_data_fingerprint

logger = logging.getLogger(__name__)

_EXEC_CACHE: WeakKeyDictionary = WeakKeyDictionary()


def _get_exec(owner: Any, ctx: cl.Context, key: tuple[Any, ...], build_fn):
    """Weakly share compiled Loopy executors per OpenCL context."""
    local_cache = getattr(owner, "_pde_executors", None)
    if local_cache is None:
        local_cache = {}
        owner._pde_executors = local_cache
    ex = local_cache.get((ctx, key))
    if ex is not None:
        return ex
    ctx_cache = _EXEC_CACHE.setdefault(ctx, {})
    ref = ctx_cache.get(key)
    if ref is not None:
        shared = ref()
        if shared is not None:
            local_cache[(ctx, key)] = shared
            return shared
    ex = build_fn().executor(ctx)
    ctx_cache[key] = weakref.ref(ex)
    local_cache[(ctx, key)] = ex
    return ex


# ---------------------------------------------------------------------------
# 1. Public configuration & kernel parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PDEConformingConfig:
    """Configuration for PDE-conforming modal acceleration on Sumpy wranglers.

    :arg enabled: Master toggle (default ``True`` when constructing a config).
    :arg source_truncation: Modal source space inside the :math:`q^d` Chebyshev
        grid: ``"max"`` (default, 100% source-exact), ``"euclidean"``
        (:math:`\\ell_2`-ball, opt-in for extra List 1 speedup and smaller
        tables on smooth isotropic fields), or ``"total"``.
    :arg strip_muted: If ``True`` (default), eliminate exact double-vanishing
        bubbles :math:`(-\\Delta + \\sigma)(\\Phi^2 w)` via oblique
        high-degree pivots per :math:`2^d` parity sector.
    :arg harm_deg: Degree :math:`p` of Sumpy's ``LinearPDEConformingVolumeTaylor``
        target space :math:`\\mathcal{H}_p`. Defaults to ``2 * q - 1`` (``q >= 6``)
        or ``2 * q - 3`` (``q in (4, 5)``) in 2D, ``q + 1`` (``q >= 4``) in 3D,
        ``3`` for ``q == 3``, and ``1`` for ``q == 2`` (well-conditioned within
        the unaliased rank bound on :math:`q^d` Gauss--Legendre grids).
    :arg truncate_l2p: If ``False`` (default), evaluate any local-expansion
        coefficients above :math:`\\mathcal{H}_p` on device via the octant-folded
        parity matvec for machine-exact L2P parity with Sumpy. If ``True``,
        fuse only the prefix representable inside :math:`\\mathcal{H}_p`.
    :arg reuse_encoded_src: If ``True`` (default), reuse the Chebyshev modes
        computed in ``form_multipoles`` during ``eval_direct`` within a single
        driver-owned FMM pass.
    :arg transform: Loopy transform target: ``"auto"``, ``"cpu"``, or ``"gpu"``.
    """

    enabled: bool = True
    source_truncation: str = "max"
    strip_muted: bool = True
    harm_deg: int | None = None
    truncate_l2p: bool = False
    reuse_encoded_src: bool = True
    transform: str = "auto"

    def __post_init__(self) -> None:
        if self.source_truncation not in ("max", "euclidean", "total"):
            raise ValueError(
                f"unknown source_truncation={self.source_truncation!r}; "
                "expected 'max', 'euclidean', or 'total'"
            )
        if self.transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={self.transform!r}; "
                "expected 'auto', 'cpu', or 'gpu'"
            )
        if self.harm_deg is not None:
            if isinstance(self.harm_deg, bool) or not isinstance(
                self.harm_deg, (int, np.integer)
            ):
                raise TypeError(
                    f"harm_deg must be an int or None, got {type(self.harm_deg).__name__}"
                )
            if int(self.harm_deg) < 0:
                raise ValueError(f"harm_deg must be non-negative, got {self.harm_deg!r}")


def normalize_pde_conforming_config(
    value: bool | str | PDEConformingConfig | dict[str, Any] | None,
) -> PDEConformingConfig | None:
    """Coerce ``bool | "auto" | PDEConformingConfig | dict | None`` to a config or ``None``."""
    if value is None or value is False:
        return None
    if value is True or value == "auto":
        return PDEConformingConfig()
    if isinstance(value, PDEConformingConfig):
        return value if value.enabled else None
    if isinstance(value, dict):
        cfg = PDEConformingConfig(**value)
        return cfg if cfg.enabled else None
    if isinstance(value, str):
        raise ValueError(
            f"unknown pde_conforming={value!r}; expected 'auto', bool, "
            "PDEConformingConfig, dict, or None"
        )
    raise TypeError(
        "pde_conforming must be 'auto', a bool, PDEConformingConfig, dict, or None; "
        f"got {type(value).__name__}"
    )


@dataclass(frozen=True)
class _ParsedPDEKernel:
    """Unwrapped axis-derivative descriptor for a supported PDE kernel."""

    kernel: Any
    base_kernel: Any
    pde_kind: str  # laplace|helmholtz|yukawa|biharmonic|stokeslet|elasticity|stresslet|brinkmanlet
    pde_order: int  # 2 or 4
    base_power: int  # homogeneous box-extent power of undifferentiated volume potential
    dim: int
    sigma: float | complex  # 0 for homogeneous; -k^2 (Helmholtz), +lam^2 (Yukawa), +k^2 (Brinkman)
    param_names: tuple[str, ...]
    tensor_comps: tuple[int, ...]
    mu: float | complex | None
    nu: float | complex | None
    tgt_axes: tuple[int, ...]
    src_axes: tuple[int, ...]
    total_deriv_alpha: tuple[int, ...]
    deriv_sign: float  # (-1)^len(src_axes), since d/dy_a G(x-y) = -d/dx_a G(x-y)

    @property
    def param_name(self) -> str | None:
        return self.param_names[0] if self.param_names else None

    @property
    def tgt_deriv_order(self) -> int:
        return len(self.tgt_axes)

    @property
    def src_deriv_order(self) -> int:
        return len(self.src_axes)

    @property
    def total_deriv_order(self) -> int:
        return len(self.tgt_axes) + len(self.src_axes)

    @property
    def base_parity_flip(self) -> int:
        mask = 0
        for comp in self.tensor_comps:
            mask ^= 1 << comp
        return mask

    @property
    def tgt_parity_flip(self) -> int:
        mask = 0
        for ax in self.tgt_axes:
            mask ^= 1 << ax
        return mask

    @property
    def total_parity_flip(self) -> int:
        mask = 0
        for ax, deg in enumerate(self.total_deriv_alpha):
            if deg & 1:
                mask ^= 1 << ax
        return mask

    @property
    def up_parity_flip(self) -> int:
        return self.base_parity_flip ^ self.total_parity_flip


def _as_scalar_param(val: Any) -> float | complex | None:
    """Convert a scalar kernel parameter to ``float | complex``, else ``None``."""
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (int, float, np.integer, np.floating)):
        v = float(val)
        return v if math.isfinite(v) else None
    if isinstance(val, (complex, np.complexfloating)):
        c = complex(val)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            return None
        return float(c.real) if c.imag == 0.0 else c
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return _as_scalar_param(val.item())
    return None


def _parse_pde_kernel(
    knl: Any, kernel_extra_kwargs: dict[str, Any]
) -> _ParsedPDEKernel | None:
    """Parse *knl* as an axis-derivative wrapper around a supported Sumpy PDE kernel."""
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        BiharmonicKernel,
        BrinkmanletKernel,
        ElasticityKernel,
        HelmholtzKernel,
        LaplaceKernel,
        StokesletKernel,
        StressletKernel,
        YukawaKernel,
    )

    tgt_axes: list[int] = []
    src_axes: list[int] = []
    cur = knl
    while True:
        if isinstance(cur, AxisTargetDerivative):
            tgt_axes.append(int(cur.axis))
            cur = cur.inner_kernel
        elif isinstance(cur, AxisSourceDerivative):
            src_axes.append(int(cur.axis))
            cur = cur.inner_kernel
        else:
            break

    dim = int(getattr(cur, "dim", 0))
    if dim not in (2, 3):
        return None

    sigma: float | complex = 0.0
    param_names: tuple[str, ...] = ()
    tensor_comps: tuple[int, ...] = ()
    mu_val: float | complex | None = None
    nu_val: float | complex | None = None

    if type(cur) is LaplaceKernel:
        pde_kind = "laplace"
        pde_order = 2
        base_power = 2
    elif type(cur) is HelmholtzKernel:
        pde_kind = "helmholtz"
        pde_order = 2
        base_power = 2
        k_name = str(cur.helmholtz_k_name)
        if k_name not in kernel_extra_kwargs:
            return None
        k_val = _as_scalar_param(kernel_extra_kwargs[k_name])
        if k_val is None:
            return None
        sigma = -(k_val * k_val)
        param_names = (k_name,)
    elif type(cur) is YukawaKernel:
        pde_kind = "yukawa"
        pde_order = 2
        base_power = 2
        lam_name = str(cur.yukawa_lambda_name)
        if lam_name not in kernel_extra_kwargs:
            return None
        lam_val = _as_scalar_param(kernel_extra_kwargs[lam_name])
        if lam_val is None:
            return None
        sigma = lam_val * lam_val
        param_names = (lam_name,)
    elif type(cur) is BiharmonicKernel:
        pde_kind = "biharmonic"
        pde_order = 4
        base_power = 4
    elif type(cur) is StokesletKernel:
        pde_kind = "stokeslet"
        pde_order = 4
        base_power = 2
        mu_name = str(cur.viscosity_mu_name)
        if mu_name not in kernel_extra_kwargs:
            return None
        mu_val = _as_scalar_param(kernel_extra_kwargs[mu_name])
        if mu_val is None or isinstance(mu_val, complex) or mu_val == 0.0:
            return None
        param_names = (mu_name,)
        tensor_comps = (int(cur.icomp), int(cur.jcomp))
    elif type(cur) is ElasticityKernel:
        pde_kind = "elasticity"
        pde_order = 4
        base_power = 2
        mu_name = str(cur.viscosity_mu_name)
        nu_name = str(cur.poisson_ratio_name)
        if mu_name not in kernel_extra_kwargs or nu_name not in kernel_extra_kwargs:
            return None
        mu_val = _as_scalar_param(kernel_extra_kwargs[mu_name])
        nu_val = _as_scalar_param(kernel_extra_kwargs[nu_name])
        if (
            mu_val is None
            or isinstance(mu_val, complex)
            or mu_val == 0.0
            or nu_val is None
            or isinstance(nu_val, complex)
            or nu_val == 1.0
        ):
            return None
        param_names = (mu_name, nu_name)
        tensor_comps = (int(cur.icomp), int(cur.jcomp))
    elif type(cur) is StressletKernel:
        pde_kind = "stresslet"
        pde_order = 4
        base_power = 1
        mu_name = str(cur.viscosity_mu_name)
        if mu_name in kernel_extra_kwargs:
            mu_val = _as_scalar_param(kernel_extra_kwargs[mu_name])
            if mu_val is None or isinstance(mu_val, complex):
                return None
            param_names = (mu_name,)
        elif any(getattr(a, "name", None) == mu_name for a in cur.get_args()):
            return None
        tensor_comps = (int(cur.icomp), int(cur.jcomp), int(cur.kcomp))
    elif type(cur) is BrinkmanletKernel:
        pde_kind = "brinkmanlet"
        pde_order = 4
        base_power = 2
        mu_name = str(cur.viscosity_mu_name)
        k_name = str(cur.darcy_impermeability_name)
        if mu_name not in kernel_extra_kwargs or k_name not in kernel_extra_kwargs:
            return None
        mu_val = _as_scalar_param(kernel_extra_kwargs[mu_name])
        k_val = _as_scalar_param(kernel_extra_kwargs[k_name])
        if (
            mu_val is None
            or isinstance(mu_val, complex)
            or mu_val == 0.0
            or k_val is None
            or isinstance(k_val, complex)
            or k_val == 0.0
        ):
            return None
        sigma = k_val * k_val
        param_names = (mu_name, k_name)
        tensor_comps = (int(cur.icomp), int(cur.jcomp))
    else:
        return None

    if any(c < 0 or c >= dim for c in tensor_comps):
        return None

    alpha = [0] * dim
    for ax in tgt_axes:
        alpha[ax] += 1
    for ax in src_axes:
        alpha[ax] += 1

    return _ParsedPDEKernel(
        kernel=knl,
        base_kernel=cur,
        pde_kind=pde_kind,
        pde_order=pde_order,
        base_power=base_power,
        dim=dim,
        sigma=sigma,
        param_names=param_names,
        tensor_comps=tensor_comps,
        mu=mu_val,
        nu=nu_val,
        tgt_axes=tuple(tgt_axes),
        src_axes=tuple(src_axes),
        total_deriv_alpha=tuple(alpha),
        deriv_sign=(-1.0) ** len(src_axes),
    )


# ---------------------------------------------------------------------------
# 2. Modal basis, Neumann particular solver, muted bubbles, and octant folding
# ---------------------------------------------------------------------------


def select_chebyshev_mode_indices(
    dim: int, q_order: int, truncation: str = "max"
) -> list[tuple[int, ...]]:
    """Return sorted 2D/3D Chebyshev multi-indices for *truncation*."""
    r2 = (q_order - 1) ** 2
    modes: list[tuple[int, ...]] = []
    if dim == 2:
        for i in range(q_order):
            for j in range(q_order):
                if truncation == "max":
                    keep = True
                elif truncation == "euclidean":
                    keep = (i * i + j * j) <= r2
                elif truncation == "total":
                    keep = (i + j) <= (q_order - 1)
                else:
                    raise ValueError(f"unknown truncation={truncation!r}")
                if keep:
                    modes.append((i, j))
    elif dim == 3:
        for i in range(q_order):
            for j in range(q_order):
                for k in range(q_order):
                    if truncation == "max":
                        keep = True
                    elif truncation == "euclidean":
                        keep = (i * i + j * j + k * k) <= r2
                    elif truncation == "total":
                        keep = (i + j + k) <= (q_order - 1)
                    else:
                        raise ValueError(f"unknown truncation={truncation!r}")
                    if keep:
                        modes.append((i, j, k))
    else:
        raise NotImplementedError(f"dim={dim} not supported")
    return modes


def _mode_parity(mi: tuple[int, ...]) -> int:
    p = 0
    for ax, v in enumerate(mi):
        if int(v) & 1:
            p |= 1 << ax
    return p


def _build_1d_gl_to_cheb(
    q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xi_unit, w_unit_1d, V_cheb_at_gl, C_gl_to_cheb)`` on ``[-1/2, 1/2]``."""
    t_gl, w_std = leggauss(q)
    xi = 0.5 * t_gl
    w1 = 0.5 * w_std
    v_cheb = chebvander(t_gl, q - 1)
    c_mat = np.linalg.inv(v_cheb)
    return xi, w1, np.ascontiguousarray(v_cheb), np.ascontiguousarray(c_mat)


def _homogeneous_monomial_layer(dim: int, deg: int) -> list[tuple[int, ...]]:
    if dim == 2:
        return [(a, deg - a) for a in range(deg + 1)]
    return [
        (a, b, deg - a - b)
        for a in range(deg + 1)
        for b in range(deg - a + 1)
    ]


def _add_deriv_axes(alpha: tuple[int, ...], *axes: int) -> tuple[int, ...]:
    out = list(alpha)
    for ax in axes:
        out[ax] += 1
    return tuple(out)


def _build_particular_solver_derivatives(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
    *,
    sigma_hat: float | complex = 0.0,
    deriv_alphas: list[tuple[int, ...]] | None = None,
    max_neumann_terms: int = 24,
    pde_kind: str = "laplace",
    tensor_comps: tuple[int, ...] = (),
    mu: float | complex | None = None,
    nu: float | complex | None = None,
) -> dict[tuple[int, ...], np.ndarray]:
    """Build exact :math:`O_h`-symmetric particular-solution matrices
    ``S_up[alpha] (n_q, n_src)`` evaluating :math:`\\partial_{\\hat{x}}^{\\alpha} \\hat{u}_p`
    at *pts_unit* in :math:`[-1/2, 1/2]^d` for every Chebyshev source mode
    :math:`T_m(2\\hat{x})` in *modes_src*.

    Supports:
    - Second-order scalar PDEs (``laplace``, ``helmholtz``, ``yukawa``):
      :math:`\\hat{u}_p = S_{\\text{neu}}(\\hat{\\sigma}) f` solving
      :math:`(-\\Delta_{\\text{unit}} + \\hat{\\sigma}) \\hat{u}_p = f`.
    - ``biharmonic``: :math:`\\hat{u}_p = S_{\\text{lap}}^2 f` solving
      :math:`\\Delta^2 \\hat{u}_p = f`.
    - ``stokeslet`` ``(i, j)``:
      :math:`\\hat{u}_{p,ij} = -\\mu^{-1}(\\delta_{ij} S_{\\text{lap}} + \\partial_i\\partial_j S_{\\text{lap}}^2) f`.
    - ``elasticity`` ``(i, j)``:
      :math:`\\hat{u}_{p,ij} = -\\mu^{-1}\\delta_{ij} S_{\\text{lap}} f - [2\\mu(1-\\nu)]^{-1}\\partial_i\\partial_j S_{\\text{lap}}^2 f`.
    - ``stresslet`` ``(i, j, k)``:
      :math:`\\hat{u}_{p,ijk} = -(\\delta_{ij}\\partial_k + \\delta_{ik}\\partial_j + \\delta_{jk}\\partial_i) S_{\\text{lap}} f - 2\\partial_i\\partial_j\\partial_k S_{\\text{lap}}^2 f`.
    - ``brinkmanlet`` ``(i, j)``:
      :math:`\\hat{u}_{p,ij} = -\\mu^{-1}(\\delta_{ij} S_{\\text{neu}}(\\hat{\\sigma}) + \\partial_i\\partial_j S_{\\text{lap}} S_{\\text{neu}}(\\hat{\\sigma})) f`.
    """
    if deriv_alphas is None:
        deriv_alphas = [(0,) * dim]
    unique_alphas = list(dict.fromkeys(deriv_alphas))
    n_src = len(modes_src)
    n_q = pts_unit.shape[1]
    is_complex = any(
        isinstance(v, complex) and v.imag != 0.0 for v in (sigma_hat, mu, nu)
    )
    work_dtype = np.complex128 if is_complex else np.float64

    max_1d = max(max(m) for m in modes_src)
    cheb_to_mon_1d = np.zeros((max_1d + 1, max_1d + 1), dtype=np.float64)
    for k in range(max_1d + 1):
        c_k = np.zeros(k + 1)
        c_k[k] = 1.0
        poly = np.polynomial.chebyshev.cheb2poly(c_k)
        cheb_to_mon_1d[: len(poly), k] = poly

    layer_cache: dict[int, list[tuple[int, ...]]] = {}
    layer_idx_cache: dict[int, dict[tuple[int, ...], int]] = {}

    def get_layer(deg: int) -> list[tuple[int, ...]]:
        lay = layer_cache.get(deg)
        if lay is None:
            lay = _homogeneous_monomial_layer(dim, deg)
            layer_cache[deg] = lay
            layer_idx_cache[deg] = {e: i for i, e in enumerate(lay)}
        return lay

    # Express source Chebyshev basis in homogeneous scaled-monomial (2x)^alpha blocks
    f_by_deg: dict[int, np.ndarray] = {}
    for col, m in enumerate(modes_src):
        if dim == 2:
            p0, p1 = cheb_to_mon_1d[:, m[0]], cheb_to_mon_1d[:, m[1]]
            for a0 in np.flatnonzero(p0):
                for a1 in np.flatnonzero(p1):
                    d = int(a0 + a1)
                    lay = get_layer(d)
                    blk = f_by_deg.get(d)
                    if blk is None:
                        blk = np.zeros((len(lay), n_src), dtype=work_dtype)
                        f_by_deg[d] = blk
                    blk[layer_idx_cache[d][(int(a0), int(a1))], col] += p0[a0] * p1[a1]
        else:
            p0 = cheb_to_mon_1d[:, m[0]]
            p1 = cheb_to_mon_1d[:, m[1]]
            p2 = cheb_to_mon_1d[:, m[2]]
            for a0 in np.flatnonzero(p0):
                for a1 in np.flatnonzero(p1):
                    for a2 in np.flatnonzero(p2):
                        d = int(a0 + a1 + a2)
                        lay = get_layer(d)
                        blk = f_by_deg.get(d)
                        if blk is None:
                            blk = np.zeros((len(lay), n_src), dtype=work_dtype)
                            f_by_deg[d] = blk
                        blk[layer_idx_cache[d][(int(a0), int(a1), int(a2))], col] += (
                            p0[a0] * p1[a1] * p2[a2]
                        )

    # Parity-blocked minimum-norm right inverse of (-Delta_unit) from deg -> deg + 2
    n_par = 1 << dim
    s_block_cache: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    def apply_s_lap(deg: int, C: np.ndarray) -> np.ndarray:
        lay_u = get_layer(deg + 2)
        sectors = s_block_cache.get(deg)
        if sectors is None:
            lay_f = get_layer(deg)
            idx_f = layer_idx_cache[deg]
            f_par = np.array([_mode_parity(e) for e in lay_f], dtype=np.int32)
            u_par = np.array([_mode_parity(e) for e in lay_u], dtype=np.int32)
            sectors = []
            for p in range(n_par):
                r_idx = np.flatnonzero(f_par == p)
                c_idx = np.flatnonzero(u_par == p)
                if r_idx.size == 0:
                    continue
                r_map = {int(r): i for i, r in enumerate(r_idx)}
                L_p = np.zeros((r_idx.size, c_idx.size), dtype=np.float64)
                for j_loc, j_glob in enumerate(c_idx.tolist()):
                    alpha = lay_u[j_glob]
                    for ax in range(dim):
                        a = alpha[ax]
                        if a >= 2:
                            beta = list(alpha)
                            beta[ax] = a - 2
                            i_glob = idx_f[tuple(beta)]
                            L_p[r_map[i_glob], j_loc] += -4.0 * a * (a - 1)
                S_p = np.linalg.pinv(L_p, rcond=1e-14)
                sectors.append((r_idx, c_idx, S_p))
            s_block_cache[deg] = sectors

        out = np.zeros((len(lay_u), C.shape[1]), dtype=C.dtype)
        for r_idx, c_idx, S_p in sectors:
            out[c_idx, :] = S_p @ C[r_idx, :]
        return out

    # Step 1: u1 = S_neu(sigma_hat) f = sum_{j >= 0} (-sigma_hat)^j S_lap^{j+1} f
    u1_by_deg: dict[int, np.ndarray] = {}
    use_neumann = sigma_hat != 0.0 and pde_kind in (
        "laplace",
        "helmholtz",
        "yukawa",
        "brinkmanlet",
    )
    n_terms = max_neumann_terms if use_neumann else 1
    cur = f_by_deg
    last_max = 0.0
    for j in range(n_terms):
        nxt: dict[int, np.ndarray] = {}
        max_nrm = 0.0
        for d, C in cur.items():
            U = apply_s_lap(d, C)
            if j > 0:
                U = (-sigma_hat) * U
            nrm = float(np.max(np.abs(U))) if U.size else 0.0
            if nrm > max_nrm:
                max_nrm = nrm
            d_u = d + 2
            nxt[d_u] = U if d_u not in nxt else (nxt[d_u] + U)
            u1_by_deg[d_u] = U.copy() if d_u not in u1_by_deg else (u1_by_deg[d_u] + U)
        cur = nxt
        last_max = max_nrm
        if use_neumann and max_nrm < 1e-16:
            break

    if use_neumann and last_max > 1e-10:
        raise RuntimeError(
            f"Neumann particular solver did not converge for sigma_hat={sigma_hat!r} "
            f"(tail={last_max:.2e}); box size exceeds supported wave-resolution limit."
        )

    # Step 2 (4th-order PDEs): u2 = S_lap u1
    # - Biharmonic/Stokes/Elasticity/Stresslet: u2 = S_lap^2 f
    # - Brinkmanlet: u2 = S_lap S_neu(sigma_hat) f = sum_{j>=0} (-sigma_hat)^j S_lap^{j+2} f
    needs_u2 = pde_kind in (
        "biharmonic",
        "stokeslet",
        "elasticity",
        "stresslet",
        "brinkmanlet",
    )
    u2_by_deg: dict[int, np.ndarray] = {}
    if needs_u2:
        for d, C in u1_by_deg.items():
            U2 = apply_s_lap(d, C)
            d_u2 = d + 2
            u2_by_deg[d_u2] = U2 if d_u2 not in u2_by_deg else (u2_by_deg[d_u2] + U2)

    # Evaluate monomial derivatives at pts_unit
    t = 2.0 * pts_unit
    max_u_deg = max(
        max(u1_by_deg.keys(), default=0),
        max(u2_by_deg.keys(), default=0),
    )
    pows = [np.vstack([t[ax] ** k for k in range(max_u_deg + 1)]) for ax in range(dim)]

    def _eval_monomial_deriv(
        u_dict: dict[int, np.ndarray], d_alpha: tuple[int, ...]
    ) -> np.ndarray:
        d_ord = sum(d_alpha)
        mat = np.zeros((n_q, n_src), dtype=work_dtype)
        for d, C in u_dict.items():
            if d < d_ord:
                continue
            lay = get_layer(d)
            keep_rows: list[int] = []
            vals_list: list[np.ndarray] = []
            for r, e in enumerate(lay):
                if any(e[ax] < d_alpha[ax] for ax in range(dim)):
                    continue
                fac = 1.0
                for ax in range(dim):
                    for m_idx in range(d_alpha[ax]):
                        fac *= 2.0 * (e[ax] - m_idx)
                v = np.full(n_q, fac, dtype=np.float64)
                for ax in range(dim):
                    rem = e[ax] - d_alpha[ax]
                    if rem > 0:
                        v *= pows[ax][rem]
                keep_rows.append(r)
                vals_list.append(v)
            if keep_rows:
                V_d = np.column_stack(vals_list)
                mat += V_d @ C[keep_rows, :]
        return mat

    results: dict[tuple[int, ...], np.ndarray] = {}
    for d_alpha in unique_alphas:
        if pde_kind in ("laplace", "helmholtz", "yukawa"):
            mat = _eval_monomial_deriv(u1_by_deg, d_alpha)
        elif pde_kind == "biharmonic":
            mat = _eval_monomial_deriv(u2_by_deg, d_alpha)
        elif pde_kind in ("stokeslet", "brinkmanlet"):
            assert mu is not None and len(tensor_comps) == 2
            ic, jc = tensor_comps
            mat = _eval_monomial_deriv(u2_by_deg, _add_deriv_axes(d_alpha, ic, jc))
            if ic == jc:
                mat = mat + _eval_monomial_deriv(u1_by_deg, d_alpha)
            mat = (-1.0 / mu) * mat
        elif pde_kind == "elasticity":
            assert mu is not None and nu is not None and len(tensor_comps) == 2
            ic, jc = tensor_comps
            mat = (-1.0 / (2.0 * mu * (1.0 - nu))) * _eval_monomial_deriv(
                u2_by_deg, _add_deriv_axes(d_alpha, ic, jc)
            )
            if ic == jc:
                mat = mat + (-1.0 / mu) * _eval_monomial_deriv(u1_by_deg, d_alpha)
        elif pde_kind == "stresslet":
            assert len(tensor_comps) == 3
            ic, jc, kc = tensor_comps
            mat = (-2.0) * _eval_monomial_deriv(
                u2_by_deg, _add_deriv_axes(d_alpha, ic, jc, kc)
            )
            if ic == jc:
                mat = mat - _eval_monomial_deriv(u1_by_deg, _add_deriv_axes(d_alpha, kc))
            if ic == kc:
                mat = mat - _eval_monomial_deriv(u1_by_deg, _add_deriv_axes(d_alpha, jc))
            if jc == kc:
                mat = mat - _eval_monomial_deriv(u1_by_deg, _add_deriv_axes(d_alpha, ic))
        else:
            raise ValueError(f"unsupported pde_kind={pde_kind!r}")
        results[d_alpha] = np.ascontiguousarray(mat)
    return results


def _build_exact_oh_symmetric_particular_solver_cheb(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
) -> np.ndarray:
    """Laplace wrapper returning ``S_up (n_q, n_src)`` for :math:`(-\\Delta_{\\text{unit}}) u_p = f_m`."""
    return _build_particular_solver_derivatives(
        dim, modes_src, pts_unit, sigma_hat=0.0, deriv_alphas=[(0,) * dim]
    )[(0,) * dim]


def _strip_muted_bubbles_basis(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
    *,
    sigma_hat: float | complex = 0.0,
    deriv_alphas: list[tuple[int, ...]] | None = None,
    pde_kind: str = "laplace",
    tensor_comps: tuple[int, ...] = (),
    mu: float | complex | None = None,
    nu: float | complex | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, ...], np.ndarray]]:
    """Build exact parity-preserving oblique active/muted decomposition stripping
    interior vanishing bubbles that lie inside *modes_src*:

    - Second-order PDEs (``laplace``, ``helmholtz``, ``yukawa``):
      :math:`(-\\Delta + \\hat{\\sigma})(\\Phi^2 w)` (active for ``max_d >= 4``).
    - Fourth-order PDEs (``biharmonic``, ``stokeslet``, ``elasticity``,
      ``stresslet``, ``brinkmanlet``):
      :math:`(-\\Delta)(-\\Delta + \\hat{\\sigma})(\\Phi^4 w)` (active for
      ``max_d >= 8``).

    Returns ``(P_act, R_act, P_mut, U_mut_by_alpha)`` satisfying
    ``R_act @ P_act + M_mut @ P_mut == I``, where ``U_mut_by_alpha[alpha]``
    evaluates :math:`\\partial_{\\hat{x}}^{\\alpha} u_{\\text{mut}}` at *pts_unit*.
    """
    if deriv_alphas is None:
        deriv_alphas = [(0,) * dim]
    unique_alphas = list(dict.fromkeys(deriv_alphas))
    n_src = len(modes_src)
    n_q = pts_unit.shape[1]
    is_complex = any(
        isinstance(v, complex) and v.imag != 0.0 for v in (sigma_hat, mu, nu)
    )
    work_dtype = np.complex128 if is_complex else np.float64
    is_fourth_order = pde_kind in (
        "biharmonic",
        "stokeslet",
        "elasticity",
        "stresslet",
        "brinkmanlet",
    )
    min_deg = 8 if is_fourth_order else 4
    mode_to_col = {m: i for i, m in enumerate(modes_src)}
    max_d = max(max(m) for m in modes_src)
    if max_d < min_deg:
        eye = np.eye(n_src, dtype=work_dtype)
        return (
            eye,
            eye,
            np.zeros((0, n_src), dtype=work_dtype),
            {a: np.zeros((n_q, 0), dtype=work_dtype) for a in unique_alphas},
        )

    d1 = np.zeros((max_d + 1, max_d + 1), dtype=np.float64)
    for n in range(1, max_d + 1):
        for k in range(n - 1, -1, -2):
            d1[k, n] = 2.0 * n * (0.5 if k == 0 else 1.0)
    d2 = 4.0 * (d1 @ d1)
    d4 = d2 @ d2 if is_fourth_order else None

    phi_pow_poly = (
        np.array([1.0, 0.0, -4.0, 0.0, 6.0, 0.0, -4.0, 0.0, 1.0])
        if is_fourth_order
        else np.array([1.0, 0.0, -2.0, 0.0, 1.0])
    )
    max_w = max_d - min_deg
    bubble_poly_1d: list[np.ndarray] = []
    bubble_cheb_1d: list[np.ndarray] = []
    for k_w in range(max_w + 1):
        poly_w = np.zeros(k_w + 1)
        poly_w[k_w] = 1.0
        pw = np.polynomial.chebyshev.cheb2poly(poly_w)
        pb = np.polynomial.polynomial.polymul(pw, phi_pow_poly)
        bubble_poly_1d.append(pb)
        c = np.polynomial.chebyshev.poly2cheb(pb)
        out = np.zeros(max_d + 1)
        out[: len(c)] = c
        bubble_cheb_1d.append(out)

    # Precompute 1D bubble values and exact derivatives (d/dx = 2 d/dt) at pts_unit
    extra_deriv_pad = (
        3
        if pde_kind == "stresslet"
        else (2 if pde_kind in ("stokeslet", "elasticity", "brinkmanlet") else 0)
    )
    max_da_1d = max((max(a) for a in unique_alphas), default=0) + extra_deriv_pad
    t = 2.0 * pts_unit
    bub_eval_1d: dict[tuple[int, int, int], np.ndarray] = {}
    for ax in range(dim):
        for k_w in range(max_w + 1):
            p_cur = bubble_poly_1d[k_w]
            for d_ord in range(max_da_1d + 1):
                bub_eval_1d[(ax, k_w, d_ord)] = (2.0**d_ord) * np.polynomial.polynomial.polyval(
                    t[ax], p_cur
                )
                p_cur = np.polynomial.polynomial.polyder(p_cur)

    def _eval_bub_deriv(w_deg: tuple[int, ...], alpha: tuple[int, ...]) -> np.ndarray:
        u_val = np.ones(n_q, dtype=np.float64)
        for a in range(dim):
            u_val *= bub_eval_1d[(a, w_deg[a], alpha[a])]
        return u_val

    def _eval_bub_lap(w_deg: tuple[int, ...], alpha: tuple[int, ...]) -> np.ndarray:
        out_val = np.zeros(n_q, dtype=np.float64)
        for ax in range(dim):
            out_val += _eval_bub_deriv(w_deg, _add_deriv_axes(alpha, ax, ax))
        return out_val

    w_candidates: list[tuple[int, ...]] = []
    if dim == 2:
        for a0 in range(max_w + 1):
            for a1 in range(max_w + 1):
                w_candidates.append((a0, a1))
    else:
        for a0 in range(max_w + 1):
            for a1 in range(max_w + 1):
                for a2 in range(max_w + 1):
                    w_candidates.append((a0, a1, a2))

    n_par = 1 << dim
    mut_by_par: list[list[tuple[np.ndarray, dict[tuple[int, ...], np.ndarray]]]] = [
        [] for _ in range(n_par)
    ]

    def _add_tensor_term(
        vec: np.ndarray, vecs_ax: list[np.ndarray], scale: float | complex
    ) -> bool:
        nz = [np.flatnonzero(np.abs(v) > 1e-14) for v in vecs_ax]
        if dim == 2:
            for i0 in nz[0]:
                for i1 in nz[1]:
                    c_id = mode_to_col.get((int(i0), int(i1)))
                    if c_id is None:
                        return False
                    vec[c_id] += scale * vecs_ax[0][i0] * vecs_ax[1][i1]
        else:
            for i0 in nz[0]:
                for i1 in nz[1]:
                    for i2 in nz[2]:
                        c_id = mode_to_col.get((int(i0), int(i1), int(i2)))
                        if c_id is None:
                            return False
                        vec[c_id] += scale * vecs_ax[0][i0] * vecs_ax[1][i1] * vecs_ax[2][i2]
        return True

    for w_deg in w_candidates:
        b1 = [bubble_cheb_1d[k] for k in w_deg]
        db1 = [d2 @ v for v in b1]
        vec = np.zeros(n_src, dtype=work_dtype)
        valid = True
        if not is_fourth_order:
            for diff_ax in range(dim):
                vecs_ax = [db1[a] if a == diff_ax else b1[a] for a in range(dim)]
                if not _add_tensor_term(vec, vecs_ax, -1.0):
                    valid = False
                    break
            if valid and sigma_hat != 0.0:
                if not _add_tensor_term(vec, b1, sigma_hat):
                    valid = False
        else:
            assert d4 is not None
            d4b1 = [d4 @ v for v in b1]
            # Delta^2 (Phi^4 w) = sum_a d_a^4 + 2 * sum_{a < b} d_a^2 d_b^2
            for ax in range(dim):
                vecs_ax = [d4b1[a] if a == ax else b1[a] for a in range(dim)]
                if not _add_tensor_term(vec, vecs_ax, 1.0):
                    valid = False
                    break
            if valid:
                for ax1 in range(dim):
                    for ax2 in range(ax1 + 1, dim):
                        vecs_ax = [
                            db1[a] if a in (ax1, ax2) else b1[a] for a in range(dim)
                        ]
                        if not _add_tensor_term(vec, vecs_ax, 2.0):
                            valid = False
                            break
                    if not valid:
                        break
            if valid and sigma_hat != 0.0:
                # (-Delta)(-Delta + sigma_hat) = Delta^2 - sigma_hat * Delta
                for diff_ax in range(dim):
                    vecs_ax = [db1[a] if a == diff_ax else b1[a] for a in range(dim)]
                    if not _add_tensor_term(vec, vecs_ax, -sigma_hat):
                        valid = False
                        break

        if valid and np.linalg.norm(vec) > 1e-12:
            u_map: dict[tuple[int, ...], np.ndarray] = {}
            for d_alpha in unique_alphas:
                if not is_fourth_order or pde_kind == "biharmonic":
                    u_val = _eval_bub_deriv(w_deg, d_alpha).astype(work_dtype, copy=False)
                elif pde_kind in ("stokeslet", "brinkmanlet"):
                    assert mu is not None and len(tensor_comps) == 2
                    ic, jc = tensor_comps
                    u_val = -_eval_bub_deriv(w_deg, _add_deriv_axes(d_alpha, ic, jc))
                    if ic == jc:
                        u_val = u_val + _eval_bub_lap(w_deg, d_alpha)
                    u_val = ((1.0 / mu) * u_val).astype(work_dtype, copy=False)
                elif pde_kind == "elasticity":
                    assert mu is not None and nu is not None and len(tensor_comps) == 2
                    ic, jc = tensor_comps
                    u_val = (-1.0 / (2.0 * mu * (1.0 - nu))) * _eval_bub_deriv(
                        w_deg, _add_deriv_axes(d_alpha, ic, jc)
                    )
                    if ic == jc:
                        u_val = u_val + (1.0 / mu) * _eval_bub_lap(w_deg, d_alpha)
                    u_val = u_val.astype(work_dtype, copy=False)
                elif pde_kind == "stresslet":
                    assert len(tensor_comps) == 3
                    ic, jc, kc = tensor_comps
                    u_val = (-2.0) * _eval_bub_deriv(
                        w_deg, _add_deriv_axes(d_alpha, ic, jc, kc)
                    )
                    if ic == jc:
                        u_val = u_val + _eval_bub_lap(w_deg, _add_deriv_axes(d_alpha, kc))
                    if ic == kc:
                        u_val = u_val + _eval_bub_lap(w_deg, _add_deriv_axes(d_alpha, jc))
                    if jc == kc:
                        u_val = u_val + _eval_bub_lap(w_deg, _add_deriv_axes(d_alpha, ic))
                    u_val = u_val.astype(work_dtype, copy=False)
                else:
                    raise ValueError(f"unsupported pde_kind={pde_kind!r}")
                u_map[d_alpha] = u_val
            mut_by_par[_mode_parity(w_deg)].append((vec, u_map))

    if not any(mut_by_par):
        eye = np.eye(n_src, dtype=work_dtype)
        return (
            eye,
            eye,
            np.zeros((0, n_src), dtype=work_dtype),
            {a: np.zeros((n_q, 0), dtype=work_dtype) for a in unique_alphas},
        )

    mode_par = [_mode_parity(m) for m in modes_src]
    piv_global: list[int] = []
    act_global: list[int] = []
    M_mut_all: list[np.ndarray] = []
    U_mut_all: dict[tuple[int, ...], list[np.ndarray]] = {a: [] for a in unique_alphas}

    for p in range(n_par):
        p_idx = [i for i, mp in enumerate(mode_par) if mp == p]
        p_mut = mut_by_par[p]
        if not p_mut:
            act_global.extend(p_idx)
            continue
        M_sub = np.column_stack([v[p_idx] for v, _ in p_mut])
        k_p = M_sub.shape[1]
        sec_order = sorted(
            range(len(p_idx)),
            key=lambda r: (
                -sum(c * c for c in modes_src[p_idx[r]]),
                -sum(modes_src[p_idx[r]]),
                -max(modes_src[p_idx[r]]),
            ),
        )
        col_sc = np.maximum(np.linalg.norm(M_sub, axis=0), 1e-30)
        M_norm = M_sub / col_sc[None, :]
        piv_local: list[int] = []
        row_basis: list[np.ndarray] = []
        for r in sec_order:
            row = M_norm[r].copy()
            for qv in row_basis:
                row -= np.vdot(qv, row) * qv
            nrm = float(np.linalg.norm(row))
            if nrm > 1e-6:
                row_basis.append(row / nrm)
                piv_local.append(r)
                if len(piv_local) == k_p:
                    break
        if len(piv_local) != k_p:
            raise RuntimeError(
                f"Failed to locate {k_p} linearly independent muted-bubble pivots"
            )
        piv_set = set(piv_local)
        for r in piv_local:
            piv_global.append(p_idx[r])
        for r in range(len(p_idx)):
            if r not in piv_set:
                act_global.append(p_idx[r])
        for v, u_map in p_mut:
            M_mut_all.append(v)
            for a in unique_alphas:
                U_mut_all[a].append(u_map[a])

    act_global.sort()
    n_act = len(act_global)
    n_mut = len(piv_global)
    M_mut = np.column_stack(M_mut_all)
    U_mut_by_alpha = {
        a: np.ascontiguousarray(np.column_stack(U_mut_all[a]), dtype=work_dtype)
        for a in unique_alphas
    }

    B = np.linalg.inv(M_mut[piv_global, :])
    P_mut = np.zeros((n_mut, n_src), dtype=work_dtype)
    P_mut[:, piv_global] = B

    R_act = np.zeros((n_src, n_act), dtype=work_dtype)
    R_act[act_global, np.arange(n_act)] = 1.0

    P_act = np.zeros((n_act, n_src), dtype=work_dtype)
    P_act[np.arange(n_act), act_global] = 1.0
    P_act[:, piv_global] = -(M_mut[act_global, :] @ B)

    if np.max(np.abs(R_act @ P_act + M_mut @ P_mut - np.eye(n_src))) >= 1e-10:
        raise RuntimeError("Oblique muted-bubble projector identity check failed")
    return (
        np.ascontiguousarray(P_act),
        np.ascontiguousarray(R_act),
        np.ascontiguousarray(P_mut),
        U_mut_by_alpha,
    )


@dataclass(frozen=True)
class _OctantButterflyMeta:
    """Lookup tables mapping positive-octant parity values to all ``q^d`` GL nodes."""

    n_par: int
    n_oct: int
    n_q: int
    oct_flat_idx: np.ndarray
    node_oct_idx_host: np.ndarray
    node_par_signs_host: np.ndarray
    node_oct_idx_dev: cla.Array
    node_par_signs_dev: cla.Array


def _build_octant_butterfly_meta(
    queue: cl.CommandQueue, dim: int, q: int, dtype: np.dtype
) -> _OctantButterflyMeta:
    """Build exact even/odd octant folding metadata for both even and odd *q*."""
    q_h = (q + 1) // 2
    offset = q - q_h
    n_par = 1 << dim
    n_oct = q_h**dim
    n_q = q**dim

    oct_ranges = [np.arange(offset, q, dtype=np.int64)] * dim
    oct_grids = np.meshgrid(*oct_ranges, indexing="ij")
    strides = [q ** (dim - 1 - a) for a in range(dim)]
    oct_flat = np.zeros(n_oct, dtype=np.int64)
    for a in range(dim):
        oct_flat += oct_grids[a].ravel() * strides[a]

    oct_strides = [q_h ** (dim - 1 - a) for a in range(dim)]
    full_grids = np.meshgrid(*([np.arange(q, dtype=np.int64)] * dim), indexing="ij")
    node_oct = np.zeros(n_q, dtype=np.int32)
    node_smask = np.zeros(n_q, dtype=np.int32)
    for a in range(dim):
        ia = full_grids[a].ravel()
        mirrored = np.maximum(ia, q - 1 - ia) - offset
        node_oct += (mirrored * oct_strides[a]).astype(np.int32)
        node_smask |= np.where(ia < offset, 1 << a, 0).astype(np.int32)

    par_signs_f64 = np.empty((n_q, n_par), dtype=np.float64)
    for p in range(n_par):
        bits = node_smask & p
        pop = (bits & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1)
        par_signs_f64[:, p] = np.where((pop & 1) == 0, 1.0, -1.0)

    node_oct_c = np.ascontiguousarray(node_oct, dtype=np.int32)
    par_signs_dev = cla.to_device(queue, np.ascontiguousarray(par_signs_f64, dtype=dtype))
    return _OctantButterflyMeta(
        n_par=n_par,
        n_oct=n_oct,
        n_q=n_q,
        oct_flat_idx=oct_flat,
        node_oct_idx_host=node_oct_c,
        node_par_signs_host=par_signs_f64,
        node_oct_idx_dev=cla.to_device(queue, node_oct_c),
        node_par_signs_dev=par_signs_dev,
    )


def _fold_modal_to_octant_matrix(
    mat_full: np.ndarray,
    col_parities: list[int],
    oct_meta: _OctantButterflyMeta,
    *,
    verify_tol: float = 1e-11,
) -> np.ndarray:
    """Pack a real or complex modal-to-nodal matrix ``(n_q, n_in)`` with column
    parities into a ``2^d``-way parity-separated positive-octant matrix
    ``(n_par * n_oct, n_in)``.
    """
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q or len(col_parities) != n_in:
        raise ValueError("Matrix shape does not match octant metadata or column parities")

    work_dtype = np.complex128 if np.iscomplexobj(mat_full) else np.float64
    M_oct = np.zeros((n_par * n_oct, n_in), dtype=work_dtype)
    oct_rows = mat_full[oct_meta.oct_flat_idx, :]
    for p in range(n_par):
        cols_p = [j for j, cp in enumerate(col_parities) if cp == p]
        if cols_p:
            M_oct[p * n_oct : (p + 1) * n_oct, cols_p] = oct_rows[:, cols_p]

    node_oct = oct_meta.node_oct_idx_host
    par_signs = oct_meta.node_par_signs_host
    recon = np.zeros_like(mat_full, dtype=work_dtype)
    for p in range(n_par):
        recon += par_signs[:, p : p + 1] * M_oct[p * n_oct + node_oct, :]
    scale = max(float(np.max(np.abs(mat_full))) if mat_full.size else 1.0, 1.0)
    err = float(np.max(np.abs(recon - mat_full))) / scale if mat_full.size else 0.0
    if err > verify_tol:
        raise RuntimeError(
            f"Modal-to-nodal matrix violated expected 2^d parity symmetry (rel err={err:.2e})"
        )
    return M_oct


# ---------------------------------------------------------------------------
# 3. Portable CPU/GPU transformed Loopy kernels
# ---------------------------------------------------------------------------


def _make_extract_modes_kernel(
    val_dtype: np.dtype, transform_kind: str, wg_size: int
) -> lp.TranslationUnit:
    """Gather selected modal indices from full ``q^d`` Chebyshev tensor."""
    knl = lp.make_kernel(
        "{[b, m]: 0 <= b < n_boxes and 0 <= m < n_modes}",
        """
        for b, m
            out[b, m] = x[b, mode_idx[m]]
        end
        """,
        [
            lp.GlobalArg("x", val_dtype, shape=("n_boxes", "n_q"), offset=lp.auto),
            lp.GlobalArg("mode_idx", np.int32, shape=("n_modes",), offset=lp.auto),
            lp.GlobalArg("out", val_dtype, shape=("n_boxes", "n_modes"), offset=lp.auto),
            lp.ValueArg("n_boxes, n_q, n_modes", np.int32),
        ],
        name=f"pde_extract_modes_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_modes >= 1",
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "m", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_batched_matvec_kernel(
    *,
    val_dtype: np.dtype,
    has_box_scale: bool,
    has_out_scale: bool,
    has_box_indices: bool,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Dense batched matvec ``out[dst[b], r] (+)= box_scale[b] * out_scale[r] * sum_c mat[r, c] * x[src[b], c]``."""
    x_dim = "n_x_boxes" if has_box_indices else "n_boxes"
    o_dim = "n_out_boxes" if has_box_indices else "n_boxes"
    val_args = (
        "n_boxes, n_x_boxes, n_out_boxes, n_in, n_out"
        if has_box_indices
        else "n_boxes, n_in, n_out"
    )
    args: list[Any] = [
        lp.GlobalArg("x", val_dtype, shape=(x_dim, "n_in"), offset=lp.auto),
        lp.GlobalArg("mat", val_dtype, shape=("n_out", "n_in"), offset=lp.auto),
        lp.GlobalArg("out", val_dtype, shape=(o_dim, "n_out"), offset=lp.auto),
        lp.ValueArg(val_args, np.int32),
    ]
    x_b = "src_idx[b]" if has_box_indices else "b"
    o_b = "dst_idx[b]" if has_box_indices else "b"
    if has_box_indices:
        args.extend([
            lp.GlobalArg("src_idx", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("dst_idx", np.int32, shape=("n_boxes",), offset=lp.auto),
        ])
    scale_parts: list[str] = []
    if has_box_scale:
        args.append(lp.GlobalArg("box_scale", val_dtype, shape=("n_boxes",), offset=lp.auto))
        scale_parts.append("box_scale[b]")
    if has_out_scale:
        args.append(lp.GlobalArg("out_scale", val_dtype, shape=("n_out",), offset=lp.auto))
        scale_parts.append("out_scale[r]")
    scale_expr = (" * ".join(scale_parts) + " * ") if scale_parts else ""
    rhs = f"{scale_expr}sum(c, mat[r, c] * x[{x_b}, c])"
    if accumulate:
        rhs = f"out[{o_b}, r] + {rhs}"
    knl = lp.make_kernel(
        "{[b, r, c]: 0 <= b < n_boxes and 0 <= r < n_out and 0 <= c < n_in}",
        f"""
        for b, r
            out[{o_b}, r] = {rhs}
        end
        """,
        args,
        name=(
            f"pde_batched_mv_{int(has_box_scale)}{int(has_out_scale)}"
            f"{int(has_box_indices)}{int(accumulate)}_{transform_kind}"
        ),
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_in >= 1 and n_out >= 1",
        silenced_warnings=["write_race(insn)"],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "r", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_parity_batched_matvec_kernel(
    *,
    val_dtype: np.dtype,
    has_box_scale: bool,
    has_out_scale: bool,
    has_box_indices: bool,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """2^d-way parity-blocked CSR batched matvec (4x sparse in 2D, 8x sparse in 3D)."""
    x_dim = "n_x_boxes" if has_box_indices else "n_boxes"
    o_dim = "n_out_boxes" if has_box_indices else "n_boxes"
    val_args = (
        "n_boxes, n_x_boxes, n_out_boxes, n_in, n_out, n_nnz"
        if has_box_indices
        else "n_boxes, n_in, n_out, n_nnz"
    )
    args: list[Any] = [
        lp.GlobalArg("x", val_dtype, shape=(x_dim, "n_in"), offset=lp.auto),
        lp.GlobalArg("mat_vals", val_dtype, shape=("n_nnz",), offset=lp.auto),
        lp.GlobalArg("row_starts", np.int32, shape=("n_out + 1",), offset=lp.auto),
        lp.GlobalArg("col_idx", np.int32, shape=("n_nnz",), offset=lp.auto),
        lp.GlobalArg("out", val_dtype, shape=(o_dim, "n_out"), offset=lp.auto),
        lp.ValueArg(val_args, np.int32),
    ]
    x_b = "src_idx[b]" if has_box_indices else "b"
    o_b = "dst_idx[b]" if has_box_indices else "b"
    if has_box_indices:
        args.extend([
            lp.GlobalArg("src_idx", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("dst_idx", np.int32, shape=("n_boxes",), offset=lp.auto),
        ])
    scale_parts: list[str] = []
    if has_box_scale:
        args.append(lp.GlobalArg("box_scale", val_dtype, shape=("n_boxes",), offset=lp.auto))
        scale_parts.append("box_scale[b]")
    if has_out_scale:
        args.append(lp.GlobalArg("out_scale", val_dtype, shape=("n_out",), offset=lp.auto))
        scale_parts.append("out_scale[r]")
    scale_expr = (" * ".join(scale_parts) + " * ") if scale_parts else ""
    rhs = f"{scale_expr}acc"
    if accumulate:
        rhs = f"out[{o_b}, r] + {rhs}"
    knl = lp.make_kernel(
        [
            "{[b, r]: 0 <= b < n_boxes and 0 <= r < n_out}",
            "{[k]: k_start <= k < k_end}",
        ],
        f"""
        for b, r
            <> xb = {x_b}
            <> ob = {o_b}
            <> k_start = row_starts[r]
            <> k_end = row_starts[r + 1]
            <> acc = sum(k, mat_vals[k] * x[xb, col_idx[k]])
            out[ob, r] = {rhs}
        end
        """,
        args,
        name=(
            f"pde_parity_mv_{int(has_box_scale)}{int(has_out_scale)}"
            f"{int(has_box_indices)}{int(accumulate)}_{transform_kind}"
        ),
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_out >= 1",
        silenced_warnings=[
            "write_race(insn)",
            "write_race(insn_1)",
            "write_race(insn_2)",
            "write_race(insn_3)",
            "write_race(insn_4)",
        ],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "r", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_octant_butterfly_scatter_kernel(
    *,
    n_par: int,
    n_oct: int,
    n_q: int,
    val_dtype: np.dtype,
    has_box_indices: bool,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Reconstruct all ``q^d`` GL nodes from positive-octant parity sectors and
    scatter directly into tree-order ``pot``.
    """
    ti_expr = "tgt_pos[b]" if has_box_indices else "b"
    rhs = (
        f"pot[tgt_gidx[{ti_expr}, t]] + val"
        if accumulate
        else "val"
    )
    args: list[Any] = [
        lp.GlobalArg("y_oct", val_dtype, shape=("n_boxes", n_par * n_oct), offset=lp.auto),
        lp.GlobalArg("node_oct_idx", np.int32, shape=(n_q,), offset=lp.auto),
        lp.GlobalArg("node_par_signs", val_dtype, shape=(n_q, n_par), offset=lp.auto),
        lp.GlobalArg(
            "tgt_gidx",
            np.int64,
            shape=("n_tboxes" if has_box_indices else "n_boxes", n_q),
            offset=lp.auto,
        ),
        lp.GlobalArg("pot", val_dtype, shape=("n_pts",), offset=lp.auto),
        lp.ValueArg("n_boxes, n_tboxes, n_pts" if has_box_indices else "n_boxes, n_pts", np.int32),
    ]
    if has_box_indices:
        args.append(lp.GlobalArg("tgt_pos", np.int32, shape=("n_boxes",), offset=lp.auto))

    knl = lp.make_kernel(
        [
            f"{{[b, t]: 0 <= b < n_boxes and 0 <= t < {n_q}}}",
            f"{{[p]: 0 <= p < {n_par}}}",
        ],
        f"""
        for b, t
            <> oi = node_oct_idx[t]
            <> val = sum(p, node_par_signs[t, p] * y_oct[b, p * {n_oct} + oi])
            pot[tgt_gidx[{ti_expr}, t]] = {rhs}
        end
        """,
        args,
        name=f"pde_octant_bfly_{int(has_box_indices)}{int(accumulate)}_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1",
        silenced_warnings=["write_race(insn)", "write_race(insn_1)", "write_race(insn_2)"],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "t", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_compressed_list1_csr_kernel(
    *,
    n_src: int,
    n_tgt: int,
    val_dtype: np.dtype,
    has_disp: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Zero-permutation compressed List 1 CSR kernel accumulating directly into
    Sumpy's ``LinearPDEConformingVolumeTaylor`` basis ``u_H (n_tboxes, n_tgt)``.
    """
    common_args: list[Any] = [
        lp.GlobalArg("src_l2", val_dtype, shape=("n_active_boxes", n_src), offset=lp.auto),
        lp.GlobalArg("T_cases_T", val_dtype, shape=("n_cases", n_src, n_tgt), offset=lp.auto),
        lp.GlobalArg("csr_starts", np.int32, shape=("n_tboxes + 1",), offset=lp.auto),
        lp.GlobalArg("pair_sbox", np.int32, shape=("n_pairs_buf",), offset=lp.auto),
        lp.GlobalArg("pair_case_idx", np.int32, shape=("n_pairs_buf",), offset=lp.auto),
        lp.GlobalArg("pair_scale", val_dtype, shape=("n_pairs_buf",), offset=lp.auto),
        lp.GlobalArg("u_H", val_dtype, shape=("n_tboxes", n_tgt), offset=lp.auto),
        lp.ValueArg("n_active_boxes, n_tboxes, n_pairs_buf, n_cases", np.int32),
    ]
    if has_disp:
        common_args.append(
            lp.GlobalArg("box_disp_mass", val_dtype, shape=("n_active_boxes",), offset=lp.auto)
        )

    if transform_kind == "gpu":
        eff_wg = min(max(wg_size, 32), max(n_tgt, 32))
        n_load_iters = (n_src + eff_wg - 1) // eff_wg
        n_h_iters = (n_tgt + eff_wg - 1) // eff_wg
        disp_init = "disp_acc = 0 {id=init_disp}" if has_disp else ""
        disp_upd = (
            "disp_acc = disp_acc + box_disp_mass[sbox] {id=upd_disp, dep=init_disp}"
            if has_disp
            else ""
        )
        store_val = (
            "(acc_h[hi2] + disp_acc) if (h_idx == 0) else acc_h[hi2]"
            if has_disp
            else "acc_h[hi2]"
        )
        store_dep = "init_acc:fma:init_disp:upd_disp" if has_disp else "init_acc:fma"
        t_vars: dict[str, Any] = {
            "x_s": lp.TemporaryVariable(
                "x_s", dtype=val_dtype, shape=(n_src,), address_space=lp.AddressSpace.LOCAL
            ),
            "acc_h": lp.TemporaryVariable(
                "acc_h", dtype=val_dtype, shape=(n_h_iters,), address_space=lp.AddressSpace.PRIVATE
            ),
        }
        if has_disp:
            t_vars["disp_acc"] = lp.TemporaryVariable(
                "disp_acc", dtype=val_dtype, shape=(), address_space=lp.AddressSpace.PRIVATE
            )

        knl = lp.make_kernel(
            [
                f"{{[ti, lid]: 0 <= ti < n_tboxes and 0 <= lid < {eff_wg}}}",
                "{[p]: p_start <= p < p_end}",
                f"{{[li]: 0 <= li < {n_load_iters}}}",
                f"{{[hi0, hi, hi2]: 0 <= hi0, hi, hi2 < {n_h_iters}}}",
                f"{{[m]: 0 <= m < {n_src}}}",
            ],
            f"""
            for ti, lid
                <> p_start = csr_starts[ti]
                <> p_end = csr_starts[ti + 1]
                for hi0
                    acc_h[hi0] = 0 {{id=init_acc}}
                end
                {disp_init}
                for p
                    <> sbox = pair_sbox[p]
                    <> cid = pair_case_idx[p]
                    <> sc = pair_scale[p]
                    for li
                        <> m_ld = lid + li * {eff_wg}
                        if m_ld < {n_src}
                            x_s[m_ld] = sc * src_l2[sbox, m_ld] {{id=load_x}}
                        end
                    end
                    for hi
                        <> h_i = lid + hi * {eff_wg}
                        if h_i < {n_tgt}
                            acc_h[hi] = acc_h[hi] + sum(m, x_s[m] * T_cases_T[cid, m, h_i]) {{id=fma, dep=init_acc:load_x}}
                        end
                    end
                    {disp_upd}
                end
                for hi2
                    <> h_idx = lid + hi2 * {eff_wg}
                    if h_idx < {n_tgt}
                        u_H[ti, h_idx] = {store_val} {{id=store, dep={store_dep}}}
                    end
                end
            end
            """,
            common_args,
            temporary_variables=t_vars,
            name="pde_comp_list1_csr_gpu",
            lang_version=(2018, 2),
            assumptions="n_tboxes >= 1",
            silenced_warnings=["write_race(load_x)", "write_race(store)"],
        )
        return lp.tag_inames(knl, {"ti": "g.0", "lid": "l.0"})

    disp_init = "disp_acc = 0 {id=init_disp}" if has_disp else ""
    disp_upd = (
        "disp_acc = disp_acc + box_disp_mass[sbox] {id=upd_disp, dep=init_disp}"
        if has_disp
        else ""
    )
    store_val = (
        "(acc[h2] + disp_acc) if (h2 == 0) else acc[h2]" if has_disp else "acc[h2]"
    )
    store_dep = "init_acc:fma:init_disp:upd_disp" if has_disp else "init_acc:fma"
    t_vars_cpu: dict[str, Any] = {
        "acc": lp.TemporaryVariable(
            "acc", dtype=val_dtype, shape=(n_tgt,), address_space=lp.AddressSpace.PRIVATE
        ),
    }
    if has_disp:
        t_vars_cpu["disp_acc"] = lp.TemporaryVariable(
            "disp_acc", dtype=val_dtype, shape=(), address_space=lp.AddressSpace.PRIVATE
        )

    knl = lp.make_kernel(
        [
            "{[ti]: 0 <= ti < n_tboxes}",
            "{[p]: p_start <= p < p_end}",
            f"{{[m]: 0 <= m < {n_src}}}",
            f"{{[h0, h1, h2]: 0 <= h0, h1, h2 < {n_tgt}}}",
        ],
        f"""
        for ti
            <> p_start = csr_starts[ti]
            <> p_end = csr_starts[ti + 1]
            for h0
                acc[h0] = 0 {{id=init_acc}}
            end
            {disp_init}
            for p
                <> sbox = pair_sbox[p]
                <> cid = pair_case_idx[p]
                <> sc = pair_scale[p]
                for m
                    <> xv = sc * src_l2[sbox, m]
                    for h1
                        acc[h1] = acc[h1] + xv * T_cases_T[cid, m, h1] {{id=fma, dep=init_acc}}
                    end
                end
                {disp_upd}
            end
            for h2
                u_H[ti, h2] = {store_val} {{id=store, dep={store_dep}}}
            end
        end
        """,
        common_args,
        temporary_variables=t_vars_cpu,
        name="pde_comp_list1_csr_cpu",
        lang_version=(2018, 2),
        assumptions="n_tboxes >= 1",
    )
    return lp.tag_inames(knl, {"ti": "g.0"})


def _make_zero_flop_l2p_add_kernel(
    val_dtype: np.dtype, transform_kind: str, wg_size: int
) -> lp.TranslationUnit:
    """Add ``rscale``-scaled Sumpy ``LinearPDEConforming`` local expansion into ``u_H``."""
    knl = lp.make_kernel(
        "{[b, h]: 0 <= b < n_lev_boxes and 0 <= h < n_copy}",
        """
        for b, h
            <> ti = tgt_pos[b]
            <> li = loc_idx[b]
            u_H[ti, h] = u_H[ti, h] + h_scale[h] * local_exps[li, h]
        end
        """,
        [
            lp.GlobalArg("local_exps", val_dtype, shape=("n_loc_boxes", "n_loc_coeffs"), offset=lp.auto),
            lp.GlobalArg("tgt_pos", np.int32, shape=("n_lev_boxes",), offset=lp.auto),
            lp.GlobalArg("loc_idx", np.int32, shape=("n_lev_boxes",), offset=lp.auto),
            lp.GlobalArg("h_scale", val_dtype, shape=("n_copy",), offset=lp.auto),
            lp.GlobalArg("u_H", val_dtype, shape=("n_tboxes", "n_tgt_h"), offset=lp.auto),
            lp.ValueArg("n_lev_boxes, n_loc_boxes, n_loc_coeffs, n_tboxes, n_tgt_h, n_copy", np.int32),
        ],
        name=f"pde_zero_flop_l2p_add_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_lev_boxes >= 1 and n_copy >= 1",
        silenced_warnings=["write_race(insn)", "write_race(insn_1)"],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "h", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_gather_scale_slice_kernel(
    val_dtype: np.dtype, transform_kind: str, wg_size: int
) -> lp.TranslationUnit:
    """Gather and scale a contiguous slice of local-expansion coefficients on device."""
    knl = lp.make_kernel(
        "{[b, k]: 0 <= b < n_lev_boxes and 0 <= k < n_slice}",
        """
        for b, k
            <> li = loc_idx[b]
            slice_out[b, k] = slice_scale[k] * local_exps[li, slice_offset + k]
        end
        """,
        [
            lp.GlobalArg("local_exps", val_dtype, shape=("n_loc_boxes", "n_loc_coeffs"), offset=lp.auto),
            lp.GlobalArg("loc_idx", np.int32, shape=("n_lev_boxes",), offset=lp.auto),
            lp.GlobalArg("slice_scale", val_dtype, shape=("n_slice",), offset=lp.auto),
            lp.GlobalArg("slice_out", val_dtype, shape=("n_lev_boxes", "n_slice"), offset=lp.auto),
            lp.ValueArg("n_lev_boxes, n_loc_boxes, n_loc_coeffs, slice_offset, n_slice", np.int32),
        ],
        name=f"pde_gather_scale_slice_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_lev_boxes >= 1 and n_slice >= 1",
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "k", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


# ---------------------------------------------------------------------------
# 4. Parity-blocked CSR matrix packing helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ParitySparseMatrixDev:
    """Compact CSR representation of a structurally sparse parity-blocked matrix."""

    n_out: int
    n_in: int
    n_nnz: int
    mat_vals_dev: cla.Array
    row_starts_dev: cla.Array
    col_idx_dev: cla.Array


def _pack_parity_matrix(
    queue: cl.CommandQueue, mat: np.ndarray, *, tol: float = 1e-13
) -> _ParitySparseMatrixDev:
    """Pack a real or complex parity-blocked matrix into device CSR.

    Uses per-column relative thresholding so high-degree Taylor columns whose
    entries scale as :math:`1/k!` are never erroneously dropped.
    """
    n_out, n_in = mat.shape
    if mat.size:
        col_thresh = tol * np.max(np.abs(mat), axis=0)
    else:
        col_thresh = np.zeros(n_in, dtype=np.float64)
    vals: list[Any] = []
    cols: list[int] = []
    starts = np.empty(n_out + 1, dtype=np.int32)
    starts[0] = 0
    for r in range(n_out):
        if tol == 0.0:
            nz = np.flatnonzero(mat[r] != 0)
        else:
            nz = np.flatnonzero(np.abs(mat[r]) > col_thresh)
        for c in nz.tolist():
            vals.append(mat[r, c])
            cols.append(int(c))
        starts[r + 1] = len(vals)
    if not vals:
        vals = [0]
        cols = [0]
    return _ParitySparseMatrixDev(
        n_out=n_out,
        n_in=n_in,
        n_nnz=len(vals),
        mat_vals_dev=cla.to_device(queue, np.asarray(vals, dtype=mat.dtype)),
        row_starts_dev=cla.to_device(queue, starts),
        col_idx_dev=cla.to_device(queue, np.asarray(cols, dtype=np.int32)),
    )


# ---------------------------------------------------------------------------
# 5. Per-target-kernel compiled state & PDEConformingBoxcodeEngine
# ---------------------------------------------------------------------------


@dataclass
class _TargetKernelState:
    """Precomputed compressed List 1, local u_p, and L2P operators for one target kernel."""

    parsed: _ParsedPDEKernel
    plan: List1CanonicalCSRPlan
    n_comp_cases: int
    T_cases_T_dev: cla.Array
    pair_cid_dev: cla.Array
    pair_scale_dev: cla.Array
    disp_w_src_dev: cla.Array | None
    disp_source_factor_dev: cla.Array | None
    # Homogeneous (sigma == 0): single S_up_oct + per-box scale; Inhomogeneous: per active tgt level
    S_up_oct_unit: _ParitySparseMatrixDev | None
    tbox_up_scale_dev: cla.Array | None
    S_up_oct_by_lev: dict[int, _ParitySparseMatrixDev]
    # L2P per level:
    # - if is_direct_add: u_H += h_scale * local_exps[:, :n_copy]
    # - else (target derivative): u_H += D_pmat @ (slice_scale * local_exps[:, :n_copy])
    # - plus optional tail_oct_pmat added to y_oct_h before butterfly scatter
    l2p_by_lev: dict[int, dict[str, Any]]


class PDEConformingBoxcodeEngine:
    """Self-contained leaf-stage accelerator attached to an ``FPNDSumpyExpansionWrangler``.

    Supports 2D and 3D Laplace, Helmholtz, Yukawa, Biharmonic, Stokeslet,
    Stresslet, Elasticity (Navier--Cauchy), and Brinkmanlet potentials,
    including single- and multi-kernel axis target/source derivatives and
    multi-source-kernel P2M.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        self.wrangler = wrangler
        self.config = config
        self._mem_pool = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(wrangler.queue))
        self._setup_done = False
        self._pending_h_accum: list[cla.Array] | None = None
        self._cached_src_raw: cla.Array | None = None
        self._cached_src_act: cla.Array | None = None
        self._cached_src_w0_dev: cla.Array | None = None
        self._p2m_level_starts_host: np.ndarray | None = None
        self._p2m_src_boxes_host: np.ndarray | None = None
        self._l2p_level_starts_host: np.ndarray | None = None
        self._l2p_tgt_boxes_host: np.ndarray | None = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for *wrangler*."""
        import sumpy.expansion.local as sel
        import sumpy.expansion.multipole as sem

        tree = wrangler.tree
        dim = int(tree.dimensions)
        if dim not in (2, 3):
            return False, f"dim={dim} not in (2, 3)"
        q = int(wrangler.quad_order)
        if q < 2:
            return False, f"quad_order={q} < 2"
        dtype = np.dtype(wrangler.dtype)
        if dtype.kind not in ("f", "c"):
            return False, f"unsupported dtype={dtype}"
        if int(getattr(wrangler, "potential_kind", 1)) != 1:
            return False, f"potential_kind={wrangler.potential_kind} != 1"
        if getattr(wrangler, "screened_mixed_split", False):
            return False, "screened_mixed_split is active"
        if wrangler.source_extra_kwargs:
            return False, "extra source kwargs present"
        if not getattr(tree, "sources_are_targets", False):
            return False, "tree.sources_are_targets is False"

        target_kernels = wrangler.tree_indep.target_kernels
        if not target_kernels:
            return False, "empty target_kernels"

        kkw = wrangler.kernel_extra_kwargs or {}
        parsed_tgts: list[_ParsedPDEKernel] = []
        for knl in target_kernels:
            pk = _parse_pde_kernel(knl, kkw)
            if pk is None or pk.dim != dim:
                return False, f"unsupported target kernel {knl!r}"
            parsed_tgts.append(pk)

        ref0 = parsed_tgts[0]
        allowed_kkeys = set(ref0.param_names)
        if set(kkw.keys()) - allowed_kkeys:
            return False, f"unsupported extra kernel kwargs {sorted(set(kkw.keys()) - allowed_kkeys)}"
        for pk in parsed_tgts[1:]:
            if pk.base_kernel != ref0.base_kernel or pk.sigma != ref0.sigma:
                return False, "mixed base kernels across target_kernels"

        # Require complex wrangler dtype whenever any target kernel or parameter is complex
        needs_complex = (
            any(
                isinstance(v, complex) and v.imag != 0.0
                for v in (ref0.sigma, ref0.mu, ref0.nu)
            )
            or any(k.is_complex_valued for k in target_kernels)
        )
        if needs_complex and dtype.kind != "c":
            return False, f"complex kernel requires complex wrangler dtype, got {dtype}"

        # Verify expansion_source_kernels share the same base kernel with axis derivatives only
        source_kernels = getattr(wrangler.tree_indep, "expansion_source_kernels", None)
        if not source_kernels:
            return False, "missing expansion source kernels"
        parsed_srcs: list[_ParsedPDEKernel] = []
        for sknl in source_kernels:
            ps = _parse_pde_kernel(sknl, kkw)
            if ps is None or ps.base_kernel != ref0.base_kernel or ps.tgt_deriv_order != 0:
                return False, f"unsupported expansion source kernel {sknl!r}"
            parsed_srcs.append(ps)
        strength_usage = getattr(wrangler.tree_indep, "strength_usage", None)
        if strength_usage is not None:
            if len(strength_usage) != len(parsed_srcs) or any(
                isinstance(u, bool) or not isinstance(u, (int, np.integer)) or int(u) < 0
                for u in strength_usage
            ):
                return False, f"unsupported strength_usage={strength_usage!r}"
        if len(parsed_srcs) == 1:
            src_axes_sorted = sorted(parsed_srcs[0].src_axes)
            for pk in parsed_tgts:
                if sorted(pk.src_axes) != src_axes_sorted:
                    return (
                        False,
                        f"source-derivative mismatch between target {pk.kernel!r} "
                        f"and source {source_kernels[0]!r}",
                    )
        else:
            allowed_src_axes = {tuple(sorted(ps.src_axes)) for ps in parsed_srcs}
            for pk in parsed_tgts:
                if (
                    pk.src_deriv_order != 0
                    and tuple(sorted(pk.src_axes)) not in allowed_src_axes
                ):
                    return (
                        False,
                        f"source-derivative mismatch between target {pk.kernel!r} "
                        f"and sources {source_kernels!r}",
                    )

        # Verify LinearPDEConformingVolumeTaylor expansions across all level orders
        for ord_val in sorted({int(o) for o in wrangler.level_orders}):
            mp_exp = wrangler.tree_indep.multipole_expansion(ord_val)
            loc_exp = wrangler.tree_indep.local_expansion(ord_val)
            if not isinstance(mp_exp, sem.LinearPDEConformingVolumeTaylorMultipoleExpansion):
                return False, f"multipole expansion {type(mp_exp).__name__} is not LinearPDEConforming"
            if not isinstance(loc_exp, sel.LinearPDEConformingVolumeTaylorLocalExpansion):
                return False, f"local expansion {type(loc_exp).__name__} is not LinearPDEConforming"

        # Verify all non-empty leaf boxes have full q^d nodes
        n_q = q**dim
        counts = tree.box_target_counts_nonchild.get(wrangler.queue)
        if np.any((counts != 0) & (counts != n_q)):
            return False, "partially populated boxes detected"

        # For parameterized PDEs (Helmholtz/Yukawa), guard the Neumann-series radius
        if ref0.sigma != 0.0:
            box_levels = tree.box_levels.get(wrangler.queue)
            active_mask = counts == n_q
            if np.any(active_mask):
                min_lev = int(np.min(box_levels[: len(counts)][active_mask]))
                b_max = float(tree.root_extent) * (0.5**min_lev)
                if abs(ref0.sigma) * (b_max * b_max) > 25.0:
                    return (
                        False,
                        f"|sigma|*b_max^2={abs(ref0.sigma) * b_max**2:.2f} exceeds "
                        "particular-solver convergence radius",
                    )

        # Verify List 1 scaling policy is supported for every target kernel
        for pk, out_knl in zip(parsed_tgts, target_kernels, strict=True):
            tables = wrangler.near_field_table[repr(out_knl)]
            if not tables:
                return False, f"missing near-field tables for {out_knl!r}"
            for tbl in tables:
                if not hasattr(tbl, "data") or not hasattr(tbl, "source_box_extent"):
                    return False, f"near-field table for {out_knl!r} lacks required data attributes"
            tbl0 = tables[0]
            eval_dtype = _list1_eval_dtype(wrangler.dtype, out_knl)
            symmetry_source_direction = _extract_symmetry_source_direction(
                out_knl, wrangler.source_extra_kwargs, wrangler.queue
            )
            for tbl in tables:
                tbl.symmetry_source_direction = symmetry_source_direction
            cache_key = (
                repr(out_knl),
                tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in tables),
                tuple(int(np.asarray(tbl.data).size) for tbl in tables),
                tuple(_table_data_fingerprint(tbl.data) for tbl in tables),
                np.dtype(eval_dtype).str,
                None
                if symmetry_source_direction is None
                else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
            )
            payload = wrangler._get_cached_nearfield_payload(
                cache_key, wrangler.queue, tbl0, tables, eval_dtype
            )
            policy = get_kernel_scaling_policy(
                out_knl,
                int(payload["table_data_shapes"]["n_tables"]),
                wrangler.list1_extra_kwargs,
                box_name="sbox",
            )
            scaling_info = scaling_power_and_log_flag(
                out_knl,
                int(payload["table_data_shapes"]["n_tables"]),
                wrangler.list1_extra_kwargs,
            )
            if scaling_info is None:
                return False, f"unsupported custom List 1 scaling policy for {out_knl!r}"
            if (
                policy.mode == "canonical_single_table"
                and scaling_info[0] != pk.base_power - pk.total_deriv_order
            ):
                return (
                    False,
                    f"List 1 scaling power {scaling_info[0]} does not match "
                    f"expected {pk.base_power - pk.total_deriv_order} for {out_knl!r}",
                )

        return True, "ok"

    def _probe_e2p(
        self,
        loc_exp,
        out_knl,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        col_indices: list[int] | None = None,
    ) -> np.ndarray:
        """Probe Sumpy ``E2PFromSingleBox(loc_exp, [out_knl])`` on a box of extent *b_ext*."""
        from sumpy.e2p import E2PFromSingleBox

        actx = self.wrangler._actx
        dim = int(self.wrangler.tree.dimensions)
        n_q = pts_c_unit.shape[1]
        n_loc = len(loc_exp)
        if col_indices is None:
            col_indices = list(range(n_loc))
        n_cols = len(col_indices)
        probe_dtype = np.complex128 if self.dtype.kind == "c" else np.float64
        eye_mat = np.zeros((n_cols, n_loc), dtype=probe_dtype)
        for row, col in enumerate(col_indices):
            eye_mat[row, col] = 1.0

        l2p_knl = E2PFromSingleBox(
            loc_exp.with_kernel(out_knl.get_base_kernel()), [out_knl]
        )
        pts_scaled = b_ext * pts_c_unit
        tgt_tile = np.tile(pts_scaled, (1, n_cols))
        starts = np.arange(n_cols + 1, dtype=np.int32) * n_q
        kkw = self.wrangler.kernel_extra_kwargs or {}
        pot_dev = l2p_knl(
            actx,
            centers=actx.from_numpy(np.zeros((dim, n_cols), dtype=np.float64)),
            targets=obj_array_1d(
                [actx.from_numpy(np.ascontiguousarray(tgt_tile[a])) for a in range(dim)]
            ),
            target_boxes=actx.from_numpy(np.arange(n_cols, dtype=np.int32)),
            box_target_starts=actx.from_numpy(starts),
            box_target_counts_nonchild=actx.from_numpy(np.full(n_cols, n_q, dtype=np.int32)),
            src_expansions=actx.from_numpy(eye_mat),
            rscale=float(rscale),
            src_base_ibox=0,
            **kkw,
        )
        if isinstance(pot_dev, (list, tuple)) or (
            isinstance(pot_dev, np.ndarray) and pot_dev.dtype == object
        ):
            pot_dev = pot_dev[0]
        return np.ascontiguousarray(actx.to_numpy(pot_dev).reshape(n_cols, n_q).T)

    def _probe_p2m(
        self,
        mp_exp,
        source_kernels: list[Any],
        pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray,
        V_src: np.ndarray,
        b_ext: float,
        rscale: float,
    ) -> np.ndarray:
        """Probe Sumpy ``P2EFromSingleBox(mp_exp, source_kernels)`` on a box of extent *b_ext*."""
        from sumpy.p2e import P2EFromSingleBox

        actx = self.wrangler._actx
        dim = int(self.wrangler.tree.dimensions)
        n_q, n_src = V_src.shape
        p2m_knl = P2EFromSingleBox(mp_exp, source_kernels)
        pts_scaled = b_ext * pts_c_unit
        pts_tile = np.tile(pts_scaled, (1, n_src))
        starts_p = np.arange(n_src + 1, dtype=np.int32) * n_q
        str_dtype = np.complex128 if self.dtype.kind == "c" else np.float64
        str_p = np.ascontiguousarray(
            ((b_ext**dim) * w_c_unit[:, None] * V_src).T.ravel(), dtype=str_dtype
        )
        kkw = self.wrangler.kernel_extra_kwargs or {}
        mp_dev = p2m_knl(
            actx,
            centers=actx.from_numpy(np.zeros((dim, n_src), dtype=np.float64)),
            sources=actx.from_numpy(pts_tile),
            source_boxes=actx.from_numpy(np.arange(n_src, dtype=np.int32)),
            box_source_starts=actx.from_numpy(starts_p),
            box_source_counts_nonchild=actx.from_numpy(np.full(n_src, n_q, dtype=np.int32)),
            strengths=[actx.from_numpy(str_p)],
            rscale=float(rscale),
            nboxes=n_src,
            tgt_base_ibox=0,
            **kkw,
        )
        if isinstance(mp_dev, (list, tuple)) or (
            isinstance(mp_dev, np.ndarray) and mp_dev.dtype == object
        ):
            mp_dev = mp_dev[0]
        return np.ascontiguousarray(actx.to_numpy(mp_dev).T, dtype=self.dtype)

    @staticmethod
    def _build_equilibrated_projector(
        V_H: np.ndarray, w_c_unit: np.ndarray, deg_H: int, q: int, dim: int
    ) -> np.ndarray:
        """Compute column-equilibrated weighted least-squares left inverse ``P_H`` of ``V_H``."""
        n_tgt_H = V_H.shape[1]
        sw = np.sqrt(w_c_unit)
        V_H_w = V_H * sw[:, None]
        col_norms = np.linalg.norm(V_H_w, axis=0)
        if float(np.min(col_norms)) <= 0.0:
            raise ValueError(f"Basis H_{deg_H} has zero column on {q}^{dim} GL grid")
        U_h, s_h, Vh_h = np.linalg.svd(V_H_w / col_norms[None, :], full_matrices=False)
        if float(s_h[-1]) <= 1e-12 * float(s_h[0]):
            raise ValueError(
                f"PDE-conforming basis H_{deg_H} is rank-deficient on {q}^{dim} GL grid "
                f"(cond={s_h[0] / max(s_h[-1], 1e-300):.2e}); reduce harm_deg."
            )
        P_H = ((Vh_h.conj().T / s_h[None, :]) / col_norms[:, None]) @ (
            U_h.conj().T * sw[None, :]
        )
        err_eq = np.max(
            np.abs((col_norms[:, None] * (P_H @ V_H - np.eye(n_tgt_H))) / col_norms[None, :])
        )
        if err_eq >= 1e-11:
            raise RuntimeError(f"P_H equilibrated residual too large: {err_eq:.2e}")
        return np.ascontiguousarray(P_H)

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return

        import sumpy.expansion.local as sel

        w = self.wrangler
        cfg = self.config
        queue = w.queue
        tree = w.tree
        trav = w.traversal
        dim = int(tree.dimensions)
        q = int(w.quad_order)
        n_q = q**dim
        dtype = np.dtype(w.dtype)
        self.dtype = dtype

        kkw = w.kernel_extra_kwargs or {}
        target_kernels = list(w.tree_indep.target_kernels)
        parsed_tgts = [_parse_pde_kernel(k, kkw) for k in target_kernels]
        assert all(p is not None for p in parsed_tgts)
        parsed_tgts_nn: list[_ParsedPDEKernel] = [p for p in parsed_tgts if p is not None]
        ref0 = parsed_tgts_nn[0]
        base_knl = ref0.base_kernel
        sigma = ref0.sigma
        is_homogeneous = sigma == 0.0

        source_kernels = list(w.tree_indep.expansion_source_kernels)
        parsed_srcs_raw = [_parse_pde_kernel(k, kkw) for k in source_kernels]
        assert all(p is not None for p in parsed_srcs_raw)
        parsed_srcs: list[_ParsedPDEKernel] = [p for p in parsed_srcs_raw if p is not None]
        raw_su = getattr(w.tree_indep, "strength_usage", None)
        strength_usage = (
            tuple(int(u) for u in raw_su)
            if raw_su is not None
            else tuple(range(len(parsed_srcs)))
        )

        # Gather per-kernel near-field payloads & canonical List 1 CSR plans
        aligned_nboxes = int(tree.box_centers.shape[1])
        counts_host = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_host[: len(tree.box_target_counts_nonchild)] = (
            tree.box_target_counts_nonchild.get(queue)
        )
        box_centers_host = tree.box_centers.get(queue)
        box_levels_host = tree.box_levels.get(queue).astype(np.int32)
        box_starts_tgt_host = tree.box_target_starts.get(queue)
        box_starts_src_host = tree.box_source_starts.get(queue)
        trav_tboxes_host = trav.target_boxes.get(queue)
        trav_nstarts_host = trav.neighbor_source_boxes_starts.get(queue)
        trav_nlists_host = trav.neighbor_source_boxes_lists.get(queue)
        particle_local_ids_host = _compute_box_local_ids(queue, tree, n_q).get(queue)

        per_knl_raw: list[tuple[list[Any], Any, Any, List1CanonicalCSRPlan, bool]] = []
        for out_knl in target_kernels:
            tables = w.near_field_table[repr(out_knl)]
            tbl0 = tables[0]
            table_ext = float(tbl0.source_box_extent)
            table_start_lev = int(round(math.log2(float(tree.root_extent) / table_ext)))
            eval_dtype = _list1_eval_dtype(w.dtype, out_knl)
            symmetry_source_direction = _extract_symmetry_source_direction(
                out_knl, w.source_extra_kwargs, queue
            )
            for tbl in tables:
                tbl.symmetry_source_direction = symmetry_source_direction
            cache_key = (
                repr(out_knl),
                tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in tables),
                tuple(int(np.asarray(tbl.data).size) for tbl in tables),
                tuple(_table_data_fingerprint(tbl.data) for tbl in tables),
                np.dtype(eval_dtype).str,
                None
                if symmetry_source_direction is None
                else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
            )
            payload = w._get_cached_nearfield_payload(
                cache_key, queue, tbl0, tables, eval_dtype
            )
            n_tbl = int(payload["table_data_shapes"]["n_tables"])
            policy = get_kernel_scaling_policy(
                out_knl, n_tbl, w.list1_extra_kwargs, box_name="sbox"
            )
            scaling_info = scaling_power_and_log_flag(
                out_knl, n_tbl, w.list1_extra_kwargs
            )
            if scaling_info is None:
                raise RuntimeError(
                    f"PDEConformingBoxcodeEngine requires supported scaling policy for {out_knl!r}"
                )
            scaling_power, has_log_disp = scaling_info
            check_single_table_source_levels(
                queue,
                policy,
                trav.neighbor_source_boxes_lists,
                tree.box_levels,
                table_start_lev,
                validation_cache=w._table_layout_validation_cache,
            )
            case_encoding_bias = float(
                (w.list1_extra_kwargs or {}).get(
                    "case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT
                )
            )
            orbit_data = payload["get_grouped_orbit_matrices"]()
            plan = build_list1_loopy_plan(
                queue=queue,
                orbit_data=orbit_data,
                box_centers=box_centers_host,
                box_levels=box_levels_host,
                box_target_starts=box_starts_tgt_host,
                box_target_counts=counts_host,
                particle_local_ids=particle_local_ids_host,
                target_boxes=trav_tboxes_host,
                neighbor_source_boxes_starts=trav_nstarts_host,
                neighbor_source_boxes_lists=trav_nlists_host,
                root_extent=float(tree.root_extent),
                table_root_extent=float(table_ext),
                table_starting_level=int(table_start_lev),
                case_encoding_bias=case_encoding_bias,
                scaling_power=scaling_power,
                has_log_disp=has_log_disp,
                per_level_tables=(policy.mode == "per_level_tables"),
                potential_kind=int(w.potential_kind),
            )
            if plan is None:
                raise RuntimeError("PDEConformingBoxcodeEngine requires fully populated q^d boxes")
            per_knl_raw.append(
                (tables, orbit_data, policy, plan, policy.mode == "per_level_tables")
            )

        # Reference geometry (box_gather_idx & target_gather_idx are identical across target kernels)
        tables0, _, _, plan0, _ = per_knl_raw[0]
        tbl0_ref = tables0[0]
        table_ext0 = float(tbl0_ref.source_box_extent)
        xi_1d, w_1d, _, C_gl_to_cheb_1d = _build_1d_gl_to_cheb(q)
        pts_tbl_unit = np.asarray(tbl0_ref.q_points, dtype=np.float64).T / table_ext0 - 0.5
        strides = np.array([q ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
        tbl_to_c = np.zeros(n_q, dtype=np.int64)
        for ax in range(dim):
            idx_ax = np.argmin(np.abs(pts_tbl_unit[ax, :, None] - xi_1d[None, :]), axis=1)
            tbl_to_c += idx_ax * strides[ax]
        if len(np.unique(tbl_to_c)) != n_q:
            raise RuntimeError("tbl0.q_points did not form a bijection with tensor-product GL grid")
        c_to_tbl = np.empty(n_q, dtype=np.int64)
        c_to_tbl[tbl_to_c] = np.arange(n_q, dtype=np.int64)

        box_gidx_c = np.ascontiguousarray(
            plan0.box_gather_idx_dev.get(queue=queue)[:, c_to_tbl], dtype=np.int64
        )
        tgt_gidx_c = np.ascontiguousarray(
            plan0.target_gather_idx_dev.get(queue=queue)[:, c_to_tbl], dtype=np.int64
        )

        grids = np.meshgrid(*([xi_1d] * dim), indexing="ij")
        pts_c_unit = np.stack([g.ravel() for g in grids], axis=0)
        w_c_unit = w_1d
        for _ in range(dim - 1):
            w_c_unit = np.multiply.outer(w_c_unit, w_1d)
        w_c_unit = w_c_unit.ravel()

        # Map tree box ids -> compact active_idx / tgt_pos and discover active levels
        n_boxes_total = int(box_levels_host.size)
        counts_nc = tree.box_target_counts_nonchild.get(queue=queue)
        box_to_active = np.full(n_boxes_total, -1, dtype=np.int32)
        box_to_tgt_pos = np.full(n_boxes_total, -1, dtype=np.int32)
        min_pid_to_active = {
            int(np.min(box_gidx_c[i])): i for i in range(plan0.n_active_boxes)
        }
        min_pid_to_tgt_pos = {
            int(np.min(tgt_gidx_c[i])): i for i in range(plan0.n_tboxes)
        }
        for bid in range(n_boxes_total):
            if int(counts_nc[bid]) == n_q:
                ai = min_pid_to_active.get(int(box_starts_src_host[bid]), -1)
                if ai >= 0:
                    box_to_active[bid] = ai
                tp = min_pid_to_tgt_pos.get(int(box_starts_tgt_host[bid]), -1)
                if tp >= 0:
                    box_to_tgt_pos[bid] = tp

        tbox_levels = np.empty(plan0.n_tboxes, dtype=np.int32)
        tbox_active_idx = np.empty(plan0.n_tboxes, dtype=np.int32)
        for bid in range(n_boxes_total):
            tp = int(box_to_tgt_pos[bid])
            if tp >= 0:
                tbox_levels[tp] = int(box_levels_host[bid])
                tbox_active_idx[tp] = int(box_to_active[bid])
        tbox_ext = float(tree.root_extent) * (0.5 ** tbox_levels.astype(np.float64))

        active_src_levels = sorted({
            int(box_levels_host[bid])
            for bid in range(n_boxes_total)
            if int(box_to_active[bid]) >= 0
        })
        active_tgt_levels = sorted({int(lv) for lv in tbox_levels.tolist()})

        # Per-level target-box index subsets (used for inhomogeneous u_p & decode)
        tgt_pos_by_lev_dev: dict[int, cla.Array] = {}
        tgt_act_by_lev_dev: dict[int, cla.Array] = {}
        for lv in active_tgt_levels:
            pos_lv = np.flatnonzero(tbox_levels == lv).astype(np.int32)
            tgt_pos_by_lev_dev[lv] = cla.to_device(queue, np.ascontiguousarray(pos_lv))
            tgt_act_by_lev_dev[lv] = cla.to_device(
                queue, np.ascontiguousarray(tbox_active_idx[pos_lv], dtype=np.int32)
            )

        oct_meta = _build_octant_butterfly_meta(queue, dim, q, dtype)

        # Source Chebyshev modal basis + optional oblique muted-bubble stripping.
        # For inhomogeneous multi-level trees, skip muted stripping so all source
        # levels share a single active modal basis.
        modes_src = select_chebyshev_mode_indices(dim, q, cfg.source_truncation)
        mode_flat_idx = np.array(
            [sum(m[a] * int(strides[a]) for a in range(dim)) for m in modes_src],
            dtype=np.int32,
        )
        n_src_raw = len(modes_src)
        src_raw_par = [_mode_parity(m) for m in modes_src]
        all_deriv_alphas = list(dict.fromkeys([pk.total_deriv_alpha for pk in parsed_tgts_nn]))

        use_strip = bool(cfg.strip_muted) and (is_homogeneous or len(active_src_levels) <= 1)
        if use_strip:
            if is_homogeneous:
                strip_sigma_hat: float | complex = 0.0
            else:
                b_single = float(tree.root_extent) * (0.5 ** active_src_levels[0])
                strip_sigma_hat = (b_single * b_single) * sigma
            P_act, R_act, P_mut, U_mut_by_alpha = _strip_muted_bubbles_basis(
                dim,
                modes_src,
                pts_c_unit,
                sigma_hat=strip_sigma_hat,
                deriv_alphas=all_deriv_alphas,
                pde_kind=ref0.pde_kind,
                tensor_comps=ref0.tensor_comps,
                mu=ref0.mu,
                nu=ref0.nu,
            )
        else:
            eye_s = np.eye(n_src_raw, dtype=np.float64)
            P_act, R_act = eye_s, eye_s
            P_mut = np.zeros((0, n_src_raw), dtype=np.float64)
            U_mut_by_alpha = {
                a: np.zeros((n_q, 0), dtype=np.float64) for a in all_deriv_alphas
            }
        n_src = R_act.shape[1]

        V_axes = [chebvander(2.0 * pts_c_unit[a], q - 1) for a in range(dim)]
        V_src_raw = np.column_stack(
            [np.prod([V_axes[a][:, m[a]] for a in range(dim)], axis=0) for m in modes_src]
        )
        V_src = np.ascontiguousarray(V_src_raw @ R_act)

        # Build Sumpy's undifferentiated LinearPDEConformingVolumeTaylor target basis H_{deg_H}
        if ref0.pde_order == 2:
            if q >= 4:
                if dim == 2:
                    default_hd = (2 * q - 1) if q >= 6 else (2 * q - 3)
                else:
                    default_hd = q + 1
            elif q == 3:
                default_hd = 3
            else:
                default_hd = 1
        else:
            # 4th-order PDEs (biharmonic / Stokes / elasticity / stresslet / Brinkman):
            # unaliased full-rank degree bound on q^d GL grids.
            if q >= 5:
                default_hd = (2 * q - 5) if dim == 2 else min(2 * q - 5, q + 2)
            else:
                default_hd = max(q - 1, 1)
        deg_H = default_hd if cfg.harm_deg is None else int(cfg.harm_deg)
        loc_H = sel.LinearPDEConformingVolumeTaylorLocalExpansion(base_knl, deg_H)
        n_tgt_H = len(loc_H)
        if n_tgt_H > n_q:
            raise ValueError(
                f"PDE-conforming basis H_{deg_H} has {n_tgt_H} modes, exceeding "
                f"{q}^{dim}={n_q} Gauss-Legendre nodes; reduce harm_deg."
            )
        h_ids = list(loc_H.get_coefficient_identifiers())
        h_par = [_mode_parity(mi) for mi in h_ids]
        loc_H_use_rscale = bool(getattr(loc_H, "use_rscale", True))

        V_H_base_unit: np.ndarray | None = None
        P_H_base_unit: np.ndarray | None = None
        V_H_oct_unit_dev: _ParitySparseMatrixDev | None = None
        V_H_base_by_lev: dict[int, np.ndarray] = {}
        P_H_base_by_lev: dict[int, np.ndarray] = {}
        V_H_oct_by_lev_dev: dict[int, _ParitySparseMatrixDev] = {}

        if is_homogeneous:
            V_H_base_unit = self._probe_e2p(loc_H, base_knl, pts_c_unit, 1.0, 1.0)
            P_H_base_unit = self._build_equilibrated_projector(
                V_H_base_unit, w_c_unit, deg_H, q, dim
            )
            V_H_oct = _fold_modal_to_octant_matrix(V_H_base_unit, h_par, oct_meta)
            V_H_oct_unit_dev = _pack_parity_matrix(queue, V_H_oct.astype(dtype), tol=0.0)
        else:
            for lv in active_tgt_levels:
                b_l = float(tree.root_extent) * (0.5**lv)
                ord_lv = int(w.level_orders[lv])
                loc_lv_exp = w.tree_indep.local_expansion(ord_lv)
                use_rs = bool(getattr(loc_lv_exp, "use_rscale", loc_H_use_rscale))
                rs_l = float(w.level_to_rscale(lv)) if use_rs else 1.0
                if ord_lv >= deg_H:
                    # Probe the prefix of loc_lv_exp itself so zero-flop L2P
                    # matches Sumpy's Taylor truncation order ord_lv identically.
                    V_lv = self._probe_e2p(
                        loc_lv_exp,
                        base_knl,
                        pts_c_unit,
                        b_l,
                        rs_l,
                        col_indices=list(range(n_tgt_H)),
                    )
                else:
                    loc_H_lv = sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                        base_knl, deg_H, use_rscale=use_rs
                    )
                    V_lv = self._probe_e2p(loc_H_lv, base_knl, pts_c_unit, b_l, rs_l)
                P_lv = self._build_equilibrated_projector(V_lv, w_c_unit, deg_H, q, dim)
                V_H_base_by_lev[lv] = V_lv
                P_H_base_by_lev[lv] = P_lv
                V_lv_oct = _fold_modal_to_octant_matrix(V_lv, h_par, oct_meta)
                V_H_oct_by_lev_dev[lv] = _pack_parity_matrix(
                    queue, V_lv_oct.astype(dtype), tol=0.0
                )

        # Build local particular solutions u_p (and derivatives) for unit box or per active level
        S_up_unit_by_alpha: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
        S_up_lev_by_alpha: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]] = {}
        if is_homogeneous:
            up_map = _build_particular_solver_derivatives(
                dim,
                modes_src,
                pts_c_unit,
                sigma_hat=0.0,
                deriv_alphas=all_deriv_alphas,
                pde_kind=ref0.pde_kind,
                tensor_comps=ref0.tensor_comps,
                mu=ref0.mu,
                nu=ref0.nu,
            )
            for d_alpha, S_oh in up_map.items():
                S_act = np.ascontiguousarray(S_oh @ R_act)
                if P_mut.shape[0] > 0:
                    S_raw = np.ascontiguousarray(
                        S_act @ P_act + U_mut_by_alpha[d_alpha] @ P_mut
                    )
                else:
                    S_raw = S_act
                S_up_unit_by_alpha[d_alpha] = (S_act, S_raw)
        else:
            for lv in active_tgt_levels:
                b_l = float(tree.root_extent) * (0.5**lv)
                s_hat = (b_l * b_l) * sigma
                up_map = _build_particular_solver_derivatives(
                    dim,
                    modes_src,
                    pts_c_unit,
                    sigma_hat=s_hat,
                    deriv_alphas=all_deriv_alphas,
                    pde_kind=ref0.pde_kind,
                    tensor_comps=ref0.tensor_comps,
                    mu=ref0.mu,
                    nu=ref0.nu,
                )
                for d_alpha, S_oh in up_map.items():
                    S_act = np.ascontiguousarray(S_oh @ R_act)
                    if P_mut.shape[0] > 0:
                        S_raw = np.ascontiguousarray(
                            S_act @ P_act + U_mut_by_alpha[d_alpha] @ P_mut
                        )
                    else:
                        S_raw = S_act
                    S_up_lev_by_alpha[(lv, d_alpha)] = (S_act, S_raw)

        # Probe P2M: once per distinct order (homogeneous) or per active source level (inhomogeneous)
        self._p2m_by_order: dict[
            int, tuple[list[tuple[_ParitySparseMatrixDev, int]], np.ndarray, bool]
        ] = {}
        self._p2m_by_lev: dict[int, list[_ParitySparseMatrixDev]] = {}
        if is_homogeneous:
            for ord_val in sorted({int(o) for o in w.level_orders}):
                mp_exp = w.tree_indep.multipole_expansion(ord_val)
                mp_use_rscale = bool(getattr(mp_exp, "use_rscale", True))
                mp_degs = np.array(
                    [sum(mi) for mi in mp_exp.get_coefficient_identifiers()], dtype=np.int32
                )
                pmats_ord: list[tuple[_ParitySparseMatrixDev, int]] = []
                for sknl, psrc in zip(source_kernels, parsed_srcs, strict=True):
                    M_p2m_ref = self._probe_p2m(
                        mp_exp, [sknl], pts_c_unit, w_c_unit, V_src, 1.0, 1.0
                    )
                    pmats_ord.append(
                        (_pack_parity_matrix(queue, M_p2m_ref), psrc.src_deriv_order)
                    )
                self._p2m_by_order[ord_val] = (
                    pmats_ord,
                    mp_degs,
                    mp_use_rscale,
                )
        else:
            for lv in active_src_levels:
                ord_lv = int(w.level_orders[lv])
                mp_exp = w.tree_indep.multipole_expansion(ord_lv)
                mp_use_rscale = bool(getattr(mp_exp, "use_rscale", True))
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = float(w.level_to_rscale(lv)) if mp_use_rscale else 1.0
                pmats_lv: list[_ParitySparseMatrixDev] = []
                for sknl in source_kernels:
                    M_p2m_lv = self._probe_p2m(
                        mp_exp, [sknl], pts_c_unit, w_c_unit, V_src, b_l, rs_l
                    )
                    pmats_lv.append(_pack_parity_matrix(queue, M_p2m_lv))
                self._p2m_by_lev[lv] = pmats_lv

        # Precompute compressed List 1, S_up, and L2P operators for EVERY target kernel
        target_states: list[_TargetKernelState] = []
        total_table_bytes = 0
        # Helper cache for homogeneous L2P operators per (k_idx, ord_val)
        for k_idx, (pk, (tables, orbit_data, _policy, plan, _is_per_lev)) in enumerate(
            zip(parsed_tgts_nn, per_knl_raw, strict=True)
        ):
            out_knl = pk.kernel
            tbl0 = tables[0]
            tbl_ext0 = float(tbl0.source_box_extent)
            d_alpha = pk.total_deriv_alpha
            d_ord = pk.total_deriv_order
            d_sgn = pk.deriv_sign
            up_pow = pk.base_power - d_ord
            up_col_par = [p ^ pk.up_parity_flip for p in src_raw_par]

            # Build octant-folded S_up operators
            S_up_oct_unit: _ParitySparseMatrixDev | None = None
            tbox_up_scale_dev: cla.Array | None = None
            S_up_oct_by_lev: dict[int, _ParitySparseMatrixDev] = {}
            if is_homogeneous:
                _, S_raw_u = S_up_unit_by_alpha[d_alpha]
                S_oct = _fold_modal_to_octant_matrix(S_raw_u, up_col_par, oct_meta)
                S_up_oct_unit = _pack_parity_matrix(queue, S_oct.astype(dtype), tol=0.0)
                tbox_up_scale_dev = cla.to_device(
                    queue, (d_sgn * (tbox_ext ** up_pow)).astype(dtype)
                )
            else:
                for lv in active_tgt_levels:
                    b_l = float(tree.root_extent) * (0.5**lv)
                    _, S_raw_lv = S_up_lev_by_alpha[(lv, d_alpha)]
                    S_scaled = (d_sgn * (b_l ** up_pow)) * S_raw_lv
                    S_oct_lv = _fold_modal_to_octant_matrix(S_scaled, up_col_par, oct_meta)
                    S_up_oct_by_lev[lv] = _pack_parity_matrix(
                        queue, S_oct_lv.astype(dtype), tol=0.0
                    )

            # Compress active List 1 cases onto undifferentiated H_{deg_H}
            pair_case_host = plan.pair_case_dev.get(queue=queue)
            pair_mat_host = plan.pair_mat_id_dev.get(queue=queue)
            pair_scale_host = plan.pair_scale_dev.get(queue=queue)
            csr_starts_host = plan.csr_starts_dev.get(queue=queue)
            n_orbits = int(orbit_data.canonical_matrices.shape[1])

            if plan.n_pairs > 0:
                pair_tlev = pair_mat_host // n_orbits
                if is_homogeneous:
                    unique_keys: list[tuple[int, int, int]] = sorted({
                        (int(tl), 0, int(c))
                        for tl, c in zip(pair_tlev, pair_case_host, strict=True)
                    })
                    pair_tgt_lv = np.zeros(plan.n_pairs, dtype=np.int32)
                else:
                    row_lens = np.diff(csr_starts_host)
                    pair_tgt_lv = np.repeat(tbox_levels, row_lens)
                    unique_keys = sorted({
                        (int(tl), int(tlv), int(c))
                        for tl, tlv, c in zip(
                            pair_tlev, pair_tgt_lv, pair_case_host, strict=True
                        )
                    })
            else:
                unique_keys = [(0, active_tgt_levels[0] if active_tgt_levels else 0, 0)]
                pair_tlev = np.zeros(0, dtype=np.int32)
                pair_tgt_lv = np.zeros(0, dtype=np.int32)

            key_to_cid = {k: i for i, k in enumerate(unique_keys)}
            n_comp_cases = len(unique_keys)
            T_cases = np.empty((n_comp_cases, n_tgt_H, n_src), dtype=dtype)
            self_cids = {
                cid
                for cid, cv in enumerate(tbl0.interaction_case_vecs)
                if all(int(v) == 0 for v in cv)
            }
            for idx_k, (tlev, tgt_lv, cid) in enumerate(unique_keys):
                oid = int(orbit_data.case_to_orbit[cid])
                fwd = orbit_data.case_fwd_perm[cid]
                Mc = orbit_data.canonical_matrices[tlev, oid]
                M_tbl = Mc[np.ix_(fwd, fwd)].T
                M_c = M_tbl[np.ix_(c_to_tbl, c_to_tbl)]
                M_on_src = M_c @ V_src
                if cid in self_cids:
                    tbl_lev_ext = float(tables[tlev].source_box_extent)
                    if is_homogeneous:
                        S_act_use = S_up_unit_by_alpha[d_alpha][0]
                    else:
                        S_act_use = S_up_lev_by_alpha[(tgt_lv, d_alpha)][0]
                    # pair_scale already carries orbit_data.case_sign[cid] in {+1, -1}
                    self_sign = float(orbit_data.case_sign[cid])
                    M_on_src = (
                        M_on_src
                        - (self_sign * d_sgn * (tbl_lev_ext ** up_pow)) * S_act_use
                    )
                P_H_use = P_H_base_unit if is_homogeneous else P_H_base_by_lev[tgt_lv]
                assert P_H_use is not None
                T_cases[idx_k] = (P_H_use @ M_on_src).astype(dtype, copy=False)

            if plan.n_pairs > 0:
                pair_comp_cid = np.array(
                    [
                        key_to_cid[(int(tl), int(tlv), int(c))]
                        for tl, tlv, c in zip(
                            pair_tlev, pair_tgt_lv, pair_case_host, strict=True
                        )
                    ],
                    dtype=np.int32,
                )
            else:
                pair_comp_cid = np.zeros(1, dtype=np.int32)

            T_cases_T_dev = cla.to_device(
                queue, np.ascontiguousarray(np.transpose(T_cases, (0, 2, 1)))
            )
            total_table_bytes += int(T_cases_T_dev.nbytes)

            # 2D Laplace rank-1 log displacement (only for undifferentiated 2D Laplace!)
            disp_w_src_dev: cla.Array | None = None
            disp_source_factor_dev: cla.Array | None = None
            if plan.disp_source_factor_dev is not None:
                assert V_H_base_unit is not None
                v0 = complex(V_H_base_unit[0, 0]) if dtype.kind == "c" else float(V_H_base_unit[0, 0])
                if not np.allclose(V_H_base_unit[:, 0], v0, rtol=1e-12, atol=1e-13):
                    raise RuntimeError(
                        "Expected mode 0 of Sumpy LinearPDEConforming basis to be constant"
                    )
                int_V_src = ((tbl_ext0**dim) / v0) * (w_c_unit @ V_src)
                disp_w_src_dev = cla.to_device(
                    queue, np.ascontiguousarray(int_V_src, dtype=dtype)
                )
                disp_source_factor_dev = cla.to_device(
                    queue, plan.disp_source_factor_dev.get(queue=queue).astype(dtype)
                )

            # Build L2P metadata per active target level
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            # Cache homogeneous E2P probes per distinct ord_val
            unit_l2p_order_cache: dict[int, dict[str, Any]] = {}
            for lv in active_tgt_levels:
                ord_lv = int(w.level_orders[lv])
                loc_exp = w.tree_indep.local_expansion(ord_lv)
                loc_use_rscale = bool(getattr(loc_exp, "use_rscale", True))
                loc_ids = list(loc_exp.get_coefficient_identifiers())
                n_loc = len(loc_ids)
                loc_degs = np.array([sum(mi) for mi in loc_ids], dtype=np.int32)
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = float(w.level_to_rscale(lv)) if loc_use_rscale else 1.0
                t_ord = pk.tgt_deriv_order

                if t_ord == 0 and (is_homogeneous or ord_lv >= deg_H):
                    # Undifferentiated target (or pure source derivative): zero-flop add!
                    n_copy = min(n_loc, n_tgt_H)
                    if loc_ids[:n_copy] != h_ids[:n_copy]:
                        raise RuntimeError(
                            "Sumpy local expansion prefix does not match LinearPDEConforming basis"
                        )
                    if is_homogeneous:
                        if ord_lv not in unit_l2p_order_cache:
                            tail_oct_dev = None
                            if (not cfg.truncate_l2p) and n_loc > n_tgt_H:
                                M_tail = self._probe_e2p(
                                    loc_exp,
                                    out_knl,
                                    pts_c_unit,
                                    1.0,
                                    1.0,
                                    col_indices=list(range(n_tgt_H, n_loc)),
                                )
                                tail_par = [_mode_parity(mi) for mi in loc_ids[n_tgt_H:]]
                                M_tail_oct = _fold_modal_to_octant_matrix(
                                    M_tail, tail_par, oct_meta
                                )
                                tail_oct_dev = _pack_parity_matrix(
                                    queue, M_tail_oct.astype(dtype), tol=0.0
                                )
                            unit_l2p_order_cache[ord_lv] = {"tail_oct": tail_oct_dev}
                        tail_oct_dev = unit_l2p_order_cache[ord_lv]["tail_oct"]
                        h_sc = ((b_l / rs_l) ** loc_degs[:n_copy]).astype(dtype)
                        tail_sc_dev = (
                            cla.to_device(
                                queue, ((b_l / rs_l) ** loc_degs[n_tgt_H:]).astype(dtype)
                            )
                            if tail_oct_dev is not None
                            else None
                        )
                    else:
                        tail_oct_dev = None
                        if (not cfg.truncate_l2p) and n_loc > n_tgt_H:
                            M_tail = self._probe_e2p(
                                loc_exp,
                                out_knl,
                                pts_c_unit,
                                b_l,
                                rs_l,
                                col_indices=list(range(n_tgt_H, n_loc)),
                            )
                            tail_par = [_mode_parity(mi) for mi in loc_ids[n_tgt_H:]]
                            M_tail_oct = _fold_modal_to_octant_matrix(
                                M_tail, tail_par, oct_meta
                            )
                            tail_oct_dev = _pack_parity_matrix(
                                queue, M_tail_oct.astype(dtype), tol=0.0
                            )
                        h_sc = np.ones(n_copy, dtype=dtype)
                        tail_sc_dev = (
                            cla.to_device(queue, np.ones(n_loc - n_tgt_H, dtype=dtype))
                            if tail_oct_dev is not None
                            else None
                        )
                    l2p_by_lev[lv] = {
                        "is_direct_add": True,
                        "n_copy": n_copy,
                        "h_scale_dev": cla.to_device(queue, h_sc),
                        "D_pmat": None,
                        "tail_offset": n_tgt_H,
                        "tail_oct_pmat": tail_oct_dev,
                        "tail_scale_dev": tail_sc_dev,
                    }
                else:
                    # Target derivative: map local_exps -> undifferentiated H_{deg_H} via
                    # parity-blocked D_k = P_H_base @ V_H_k!
                    # For Laplace, d^alpha lowers degree by t_ord so deg <= deg_H + t_ord
                    # maps EXACTLY into H_{deg_H}.
                    max_copy_deg = deg_H + t_ord if is_homogeneous else deg_H
                    copy_cols = [i for i, d in enumerate(loc_degs.tolist()) if d <= max_copy_deg]
                    n_copy = len(copy_cols)
                    # Contiguous prefix check (Sumpy orders identifiers by ascending total degree)
                    assert copy_cols == list(range(n_copy)), (
                        "Expected ascending total-degree ordering in Sumpy local expansion"
                    )
                    if is_homogeneous:
                        if ord_lv not in unit_l2p_order_cache:
                            assert P_H_base_unit is not None
                            V_k_copy = self._probe_e2p(
                                loc_exp, out_knl, pts_c_unit, 1.0, 1.0, col_indices=copy_cols
                            )
                            D_k = (P_H_base_unit @ V_k_copy).astype(dtype, copy=False)
                            D_pmat = _pack_parity_matrix(queue, D_k)
                            tail_oct_dev = None
                            if (not cfg.truncate_l2p) and n_loc > n_copy:
                                M_tail = self._probe_e2p(
                                    loc_exp,
                                    out_knl,
                                    pts_c_unit,
                                    1.0,
                                    1.0,
                                    col_indices=list(range(n_copy, n_loc)),
                                )
                                tail_par = [
                                    _mode_parity(mi) ^ pk.tgt_parity_flip
                                    for mi in loc_ids[n_copy:]
                                ]
                                M_tail_oct = _fold_modal_to_octant_matrix(
                                    M_tail, tail_par, oct_meta
                                )
                                tail_oct_dev = _pack_parity_matrix(
                                    queue, M_tail_oct.astype(dtype), tol=0.0
                                )
                            unit_l2p_order_cache[ord_lv] = {
                                "D_pmat": D_pmat,
                                "tail_oct": tail_oct_dev,
                            }
                        D_pmat = unit_l2p_order_cache[ord_lv]["D_pmat"]
                        tail_oct_dev = unit_l2p_order_cache[ord_lv]["tail_oct"]
                        slice_sc = (
                            (b_l ** (-t_ord)) * ((b_l / rs_l) ** loc_degs[:n_copy])
                        ).astype(dtype)
                        tail_sc_dev = (
                            cla.to_device(
                                queue,
                                (
                                    (b_l ** (-t_ord)) * ((b_l / rs_l) ** loc_degs[n_copy:])
                                ).astype(dtype),
                            )
                            if tail_oct_dev is not None
                            else None
                        )
                        tail_offset = n_copy
                    else:
                        P_lv = P_H_base_by_lev[lv]
                        V_lv = V_H_base_by_lev[lv]
                        V_k_all = self._probe_e2p(
                            loc_exp,
                            out_knl,
                            pts_c_unit,
                            b_l,
                            rs_l,
                            col_indices=list(range(n_loc if not cfg.truncate_l2p else n_copy)),
                        )
                        D_k = (P_lv @ V_k_all[:, :n_copy]).astype(dtype, copy=False)
                        D_pmat = _pack_parity_matrix(queue, D_k)
                        slice_sc = np.ones(n_copy, dtype=dtype)
                        tail_oct_dev = None
                        tail_sc_dev = None
                        tail_offset = 0
                        if not cfg.truncate_l2p:
                            # Exact residual across all n_loc coeffs: V_k_all - V_H_base @ [D_k, 0]
                            M_rem = V_k_all.copy()
                            M_rem[:, :n_copy] -= V_lv @ D_k
                            if float(np.max(np.abs(M_rem))) > 1e-14 * max(
                                float(np.max(np.abs(V_k_all))), 1.0
                            ):
                                rem_par = [
                                    _mode_parity(mi) ^ pk.tgt_parity_flip for mi in loc_ids
                                ]
                                M_rem_oct = _fold_modal_to_octant_matrix(
                                    M_rem, rem_par, oct_meta
                                )
                                tail_oct_dev = _pack_parity_matrix(
                                    queue, M_rem_oct.astype(dtype), tol=0.0
                                )
                                tail_sc_dev = cla.to_device(queue, np.ones(n_loc, dtype=dtype))
                                tail_offset = 0

                    l2p_by_lev[lv] = {
                        "is_direct_add": False,
                        "n_copy": n_copy,
                        "h_scale_dev": cla.to_device(queue, slice_sc),
                        "D_pmat": D_pmat,
                        "tail_offset": tail_offset,
                        "tail_oct_pmat": tail_oct_dev,
                        "tail_scale_dev": tail_sc_dev,
                    }

            target_states.append(
                _TargetKernelState(
                    parsed=pk,
                    plan=plan,
                    n_comp_cases=n_comp_cases,
                    T_cases_T_dev=T_cases_T_dev,
                    pair_cid_dev=cla.to_device(queue, pair_comp_cid),
                    pair_scale_dev=cla.to_device(queue, pair_scale_host.astype(dtype)),
                    disp_w_src_dev=disp_w_src_dev,
                    disp_source_factor_dev=disp_source_factor_dev,
                    S_up_oct_unit=S_up_oct_unit,
                    tbox_up_scale_dev=tbox_up_scale_dev,
                    S_up_oct_by_lev=S_up_oct_by_lev,
                    l2p_by_lev=l2p_by_lev,
                )
            )

        self.dim = dim
        self.q = q
        self.n_q = n_q
        self.n_src = n_src
        self.n_src_raw = n_src_raw
        self.n_tgt_H = n_tgt_H
        self.harm_deg = deg_H
        self.is_homogeneous = is_homogeneous
        self.pde_kind = ref0.pde_kind
        self.n_target_kernels = len(target_states)
        self.n_comp_cases = target_states[0].n_comp_cases
        self.plan = plan0
        self.table_bytes = total_table_bytes
        self._parsed_srcs = parsed_srcs
        self._strength_usage = strength_usage
        self._target_states = target_states
        self._active_tgt_levels = active_tgt_levels
        self._oct_meta = oct_meta
        self._box_to_active = box_to_active
        self._box_to_tgt_pos = box_to_tgt_pos
        self._tbox_active_dev = cla.to_device(queue, tbox_active_idx)
        self._tbox_range_dev = cla.to_device(
            queue, np.arange(plan0.n_tboxes, dtype=np.int32)
        )
        self._tgt_pos_by_lev_dev = tgt_pos_by_lev_dev
        self._tgt_act_by_lev_dev = tgt_act_by_lev_dev
        self._box_gidx_c_dev = cla.to_device(queue, box_gidx_c)
        self._tgt_gidx_c_dev = cla.to_device(queue, tgt_gidx_c)
        self._c1d_dev = tuple([cla.to_device(queue, C_gl_to_cheb_1d.astype(dtype))] * dim)
        self._mode_flat_idx_dev = cla.to_device(queue, mode_flat_idx)
        self._p_act_parity = (
            _pack_parity_matrix(queue, np.ascontiguousarray(P_act, dtype=dtype))
            if use_strip and n_src < n_src_raw
            else None
        )
        self._V_H_oct_unit_dev = V_H_oct_unit_dev
        self._V_H_oct_by_lev_dev = V_H_oct_by_lev_dev

        # Tree-order inverse canonical GL weights for recovering bare f from src_weights
        inv_w_tree = np.zeros(int(tree.nsources), dtype=dtype)
        for bid in range(n_boxes_total):
            ai = int(box_to_active[bid])
            if ai >= 0:
                b_l = float(tree.root_extent) * (0.5 ** int(box_levels_host[bid]))
                inv_w_tree[box_gidx_c[ai]] = (1.0 / ((b_l**dim) * w_c_unit)).astype(dtype)
        self._inv_w_tree_dev = cla.to_device(queue, inv_w_tree)
        self._active_src_mask_dev = cla.to_device(
            queue, (inv_w_tree != 0).astype(dtype)
        )

        self._p2m_level_cache: dict[
            tuple[int, int], tuple[cla.Array, cla.Array, cla.Array | None]
        ] = {}
        self._l2p_box_cache: dict[int, tuple[cla.Array, cla.Array]] = {}
        self._setup_done = True

    def _encode_src_modes(
        self, values_tree_dev: cla.Array, *, is_weighted: bool
    ) -> tuple[cla.Array, cla.Array, cl.Event]:
        """Separable O(q^{d+1}) 1D Chebyshev transform -> ``(src_raw, src_act, evt)``."""
        queue = self.wrangler.queue
        tf = self.config.transform
        kind, wg = resolve_transform_kind(queue, tf)
        alloc = self._mem_pool
        n_act = self.plan.n_active_boxes
        q_shape = (self.q,) * self.dim

        f_flat, evt = gather_leaf_particles(
            queue,
            values_tree_dev.reshape(1, int(values_tree_dev.size)),
            self._box_gidx_c_dev,
            weights_dev=(self._inv_w_tree_dev if is_weighted else None),
            transform=tf,
            cache_owner=self,
            allocator=alloc,
        )
        f_nd = f_flat.reshape(n_act, *q_shape)
        cheb_nd, evt = tensor_contract_nd(
            queue,
            f_nd,
            self._c1d_dev,
            transform=tf,
            cache_owner=self,
            wait_for=[evt],
            allocator=alloc,
        )
        del f_flat, f_nd

        src_raw = cla.empty(queue, (n_act, self.n_src_raw), dtype=self.dtype, allocator=alloc)
        ex_ext = _get_exec(
            self,
            queue.context,
            ("extract_modes", self.dtype.str, kind, wg),
            lambda: _make_extract_modes_kernel(self.dtype, kind, wg),
        )
        evt, _ = ex_ext(
            queue,
            x=cheb_nd.reshape(n_act, self.n_q),
            mode_idx=self._mode_flat_idx_dev,
            out=src_raw,
            n_boxes=n_act,
            n_q=self.n_q,
            n_modes=self.n_src_raw,
            wait_for=[evt],
        )
        del cheb_nd
        if self._p_act_parity is None:
            return src_raw, src_raw, evt

        src_act = cla.empty(queue, (n_act, self.n_src), dtype=self.dtype, allocator=alloc)
        evt = self._run_parity_matvec(
            src_raw,
            self._p_act_parity,
            src_act,
            n_boxes=n_act,
            accumulate=False,
            wait_for=[evt],
        )
        return src_raw, src_act, evt

    def _run_parity_matvec(
        self,
        x_dev: cla.Array,
        pmat: _ParitySparseMatrixDev,
        out_dev: cla.Array,
        *,
        n_boxes: int,
        src_idx_dev: cla.Array | None = None,
        dst_idx_dev: cla.Array | None = None,
        box_scale_dev: cla.Array | None = None,
        out_scale_dev: cla.Array | None = None,
        accumulate: bool = False,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        queue = self.wrangler.queue
        kind, wg = resolve_transform_kind(queue, self.config.transform)
        has_idx = src_idx_dev is not None
        has_bs = box_scale_dev is not None
        has_os = out_scale_dev is not None
        ex = _get_exec(
            self,
            queue.context,
            ("parity_mv", self.dtype.str, has_bs, has_os, has_idx, accumulate, kind, wg),
            lambda: _make_parity_batched_matvec_kernel(
                val_dtype=self.dtype,
                has_box_scale=has_bs,
                has_out_scale=has_os,
                has_box_indices=has_idx,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        kwargs: dict[str, Any] = dict(
            x=x_dev,
            mat_vals=pmat.mat_vals_dev,
            row_starts=pmat.row_starts_dev,
            col_idx=pmat.col_idx_dev,
            out=out_dev,
            n_boxes=n_boxes,
            n_in=pmat.n_in,
            n_out=pmat.n_out,
            n_nnz=pmat.n_nnz,
            wait_for=wait_for or [],
        )
        if has_idx:
            kwargs["n_x_boxes"] = int(x_dev.shape[0])
            kwargs["n_out_boxes"] = int(out_dev.shape[0])
            kwargs["src_idx"] = src_idx_dev
            kwargs["dst_idx"] = dst_idx_dev
        if has_bs:
            kwargs["box_scale"] = box_scale_dev
        if has_os:
            kwargs["out_scale"] = out_scale_dev
        evt, _ = ex(queue, **kwargs)
        return evt

    def _run_octant_butterfly_scatter(
        self,
        y_oct_dev: cla.Array,
        pot_dev: cla.Array,
        *,
        accumulate: bool,
        tgt_pos_dev: cla.Array | None = None,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        queue = self.wrangler.queue
        kind, wg = resolve_transform_kind(queue, self.config.transform)
        om = self._oct_meta
        has_idx = tgt_pos_dev is not None
        ex = _get_exec(
            self,
            queue.context,
            (
                "oct_bfly",
                om.n_par,
                om.n_oct,
                om.n_q,
                self.dtype.str,
                has_idx,
                accumulate,
                kind,
                wg,
            ),
            lambda: _make_octant_butterfly_scatter_kernel(
                n_par=om.n_par,
                n_oct=om.n_oct,
                n_q=om.n_q,
                val_dtype=self.dtype,
                has_box_indices=has_idx,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        kwargs: dict[str, Any] = dict(
            y_oct=y_oct_dev,
            node_oct_idx=om.node_oct_idx_dev,
            node_par_signs=om.node_par_signs_dev,
            tgt_gidx=self._tgt_gidx_c_dev,
            pot=pot_dev,
            n_boxes=int(y_oct_dev.shape[0]),
            n_pts=int(pot_dev.size),
            wait_for=wait_for or [],
        )
        if has_idx:
            kwargs["n_tboxes"] = self.plan.n_tboxes
            kwargs["tgt_pos"] = tgt_pos_dev
        evt, _ = ex(queue, **kwargs)
        return evt

    def _decode_u_H_to_pot(
        self,
        u_H: cla.Array,
        pot_dev: cla.Array,
        *,
        accumulate: bool,
        extra_tail_by_lev: dict[int, tuple[cla.Array, _ParitySparseMatrixDev, cla.Array]] | None,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Decode ``u_H (n_tboxes, n_tgt_H)`` (plus optional per-level tail) into ``pot_dev``."""
        queue = self.wrangler.queue
        alloc = self._mem_pool
        om = self._oct_meta
        plan = self.plan
        evt = cl.enqueue_marker(queue, wait_for=wait_for)

        if self.is_homogeneous:
            assert self._V_H_oct_unit_dev is not None
            y_oct_h = cla.empty(
                queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
            )
            evt = self._run_parity_matvec(
                u_H,
                self._V_H_oct_unit_dev,
                y_oct_h,
                n_boxes=plan.n_tboxes,
                accumulate=False,
                wait_for=[evt],
            )
            if extra_tail_by_lev:
                for tail_in, tail_pmat, tgt_pos_dev in extra_tail_by_lev.values():
                    n_lv = int(tgt_pos_dev.size)
                    evt = self._run_parity_matvec(
                        tail_in,
                        tail_pmat,
                        y_oct_h,
                        n_boxes=n_lv,
                        src_idx_dev=self._tbox_range_dev[:n_lv],
                        dst_idx_dev=tgt_pos_dev,
                        accumulate=True,
                        wait_for=[evt],
                    )
            evt = self._run_octant_butterfly_scatter(
                y_oct_h, pot_dev, accumulate=accumulate, wait_for=[evt]
            )
            del y_oct_h
            return evt

        # Parameterized PDE: decode each active target level with its own V_H_oct_by_lev[lv]
        for lv in self._active_tgt_levels:
            if extra_tail_by_lev and lv in extra_tail_by_lev:
                tail_in, tail_pmat, tgt_pos_lv = extra_tail_by_lev[lv]
            else:
                tail_in, tail_pmat = None, None
                tgt_pos_lv = self._tgt_pos_by_lev_dev[lv]
            n_lv = int(tgt_pos_lv.size)
            y_oct_lv = cla.empty(
                queue, (n_lv, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
            )
            evt = self._run_parity_matvec(
                u_H,
                self._V_H_oct_by_lev_dev[lv],
                y_oct_lv,
                n_boxes=n_lv,
                src_idx_dev=tgt_pos_lv,
                dst_idx_dev=self._tbox_range_dev[:n_lv],
                accumulate=False,
                wait_for=[evt],
            )
            if tail_in is not None and tail_pmat is not None:
                evt = self._run_parity_matvec(
                    tail_in,
                    tail_pmat,
                    y_oct_lv,
                    n_boxes=n_lv,
                    accumulate=True,
                    wait_for=[evt],
                )
            evt = self._run_octant_butterfly_scatter(
                y_oct_lv,
                pot_dev,
                accumulate=accumulate,
                tgt_pos_dev=tgt_pos_lv,
                wait_for=[evt],
            )
            del y_oct_lv
        return evt

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers (safe to call in ``finally`` blocks)."""
        self._pending_h_accum = None
        self._cached_src_raw = None
        self._cached_src_act = None
        self._cached_src_w0_dev = None

    # --- Stage 1: Parity-blocked compressed P2M ---

    def form_multipoles(
        self,
        level_start_source_box_nrs,
        source_boxes,
        src_weights,
    ):
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue
        actx = w._actx
        mpoles = w.multipole_expansion_zeros(actx)

        if self._p2m_level_starts_host is None:
            self._p2m_level_starts_host = actx.to_numpy(level_start_source_box_nrs)
            self._p2m_src_boxes_host = actx.to_numpy(source_boxes)
        level_starts = self._p2m_level_starts_host
        src_boxes_host = self._p2m_src_boxes_host
        assert src_boxes_host is not None

        self._cached_src_raw = None
        self._cached_src_act = None
        self._cached_src_w0_dev = None
        encoded_by_u: dict[int, tuple[cla.Array, cla.Array, cl.Event]] = {}
        n_srcs = len(self._parsed_srcs)
        for u_idx in dict.fromkeys(self._strength_usage):
            src_wu = src_weights[u_idx].with_queue(queue)
            s_raw, s_act, s_evt = self._encode_src_modes(src_wu, is_weighted=True)
            encoded_by_u[u_idx] = (s_raw, s_act, s_evt)
            if (
                n_srcs == 1
                and self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
            ):
                s_raw.add_event(s_evt)
                s_act.add_event(s_evt)
                self._cached_src_raw = s_raw
                self._cached_src_act = s_act
                self._cached_src_w0_dev = src_wu

        evt_last: cl.Event | None = None
        for s_idx, u_idx in enumerate(self._strength_usage):
            _, src_act_dev, s_evt = encoded_by_u[u_idx]
            wait_s = [s_evt] if evt_last is None else [evt_last, s_evt]
            evt = cl.enqueue_marker(queue, wait_for=wait_s)
            for lev in range(w.tree.nlevels):
                start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
                if start == stop:
                    continue
                src_lev_start_ibox, mp_view = w.multipole_expansions_view(mpoles, lev)
                cache_key = (lev, s_idx)
                if self.is_homogeneous:
                    ord_val = int(w.level_orders[lev])
                    pmats_ord, mp_degs, mp_use_rscale = self._p2m_by_order[ord_val]
                    pmat, src_d_ord = pmats_ord[s_idx]
                    if cache_key not in self._p2m_level_cache:
                        lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                        act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                        dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                        b_l = float(w.tree.root_extent) * (0.5**lev)
                        rs_l = float(w.level_to_rscale(lev)) if mp_use_rscale else 1.0
                        out_sc = (
                            (b_l ** (self.dim - src_d_ord)) * ((b_l / rs_l) ** mp_degs)
                        ).astype(self.dtype)
                        self._p2m_level_cache[cache_key] = (
                            cla.to_device(queue, act_ids),
                            cla.to_device(queue, dst_ids),
                            cla.to_device(queue, out_sc),
                        )
                else:
                    pmat = self._p2m_by_lev[lev][s_idx]
                    if cache_key not in self._p2m_level_cache:
                        lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                        act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                        dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                        self._p2m_level_cache[cache_key] = (
                            cla.to_device(queue, act_ids),
                            cla.to_device(queue, dst_ids),
                            None,
                        )

                act_ids_dev, dst_ids_dev, out_sc_dev = self._p2m_level_cache[cache_key]
                evt = self._run_parity_matvec(
                    src_act_dev,
                    pmat,
                    mp_view,
                    n_boxes=stop - start,
                    src_idx_dev=act_ids_dev,
                    dst_idx_dev=dst_ids_dev,
                    out_scale_dev=out_sc_dev,
                    accumulate=(s_idx > 0),
                    wait_for=[evt],
                )
                mp_view.add_event(evt)
            evt_last = evt

        return mpoles, w._stage_timing(timing_start)

    # --- Stage 2: Compressed List 1 into H_{deg_H} + Online Octant-Folded u_p ---

    def eval_direct(
        self,
        mode_coefs,
        *,
        defer_decode: bool = False,
    ):
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue
        alloc = self._mem_pool
        om = self._oct_meta
        kind, wg = resolve_transform_kind(queue, self.config.transform)

        can_reuse_cached = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
            and self._cached_src_w0_dev is not None
        )
        f_dev = mode_coefs.with_queue(queue)
        if can_reuse_cached:
            assert self._cached_src_w0_dev is not None
            # Reuse P2M-encoded modes only when src_weights / w_canon matches
            # the supplied bare density mode_coefs on active leaf nodes.
            f_p2m_dev = self._cached_src_w0_dev * self._inv_w_tree_dev
            f_masked_dev = f_dev * self._active_src_mask_dev
            diff_max = float(cla.max(abs(f_p2m_dev - f_masked_dev), queue=queue).get())
            ref_max = float(cla.max(abs(f_masked_dev), queue=queue).get())
            can_reuse_cached = diff_max <= (1e-12 * max(ref_max, 1.0) + 1e-13)

        if can_reuse_cached:
            assert self._cached_src_raw is not None
            assert self._cached_src_act is not None
            src_raw_dev = self._cached_src_raw
            src_act_dev = self._cached_src_act
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_src_w0_dev = None
            evt = cl.enqueue_marker(
                queue,
                wait_for=list(getattr(src_raw_dev, "events", ()))
                + list(getattr(src_act_dev, "events", ())),
            )
        else:
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_src_w0_dev = None
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(f_dev, is_weighted=False)

        pot = w.output_zeros()
        pending_list: list[cla.Array] = []

        for k_idx, st in enumerate(self._target_states):
            plan = st.plan
            # 1. Online local particular solution u_p via octant-folded parity matvec + butterfly
            if self.is_homogeneous:
                assert st.S_up_oct_unit is not None
                y_oct_up = cla.empty(
                    queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
                )
                evt = self._run_parity_matvec(
                    src_raw_dev,
                    st.S_up_oct_unit,
                    y_oct_up,
                    n_boxes=plan.n_tboxes,
                    src_idx_dev=self._tbox_active_dev,
                    dst_idx_dev=self._tbox_range_dev,
                    box_scale_dev=st.tbox_up_scale_dev,
                    accumulate=False,
                    wait_for=[evt],
                )
                evt = self._run_octant_butterfly_scatter(
                    y_oct_up, pot[k_idx], accumulate=False, wait_for=[evt]
                )
                del y_oct_up
            else:
                for lv in self._active_tgt_levels:
                    tgt_pos_lv = self._tgt_pos_by_lev_dev[lv]
                    tgt_act_lv = self._tgt_act_by_lev_dev[lv]
                    n_lv = int(tgt_pos_lv.size)
                    y_oct_up = cla.empty(
                        queue, (n_lv, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
                    )
                    evt = self._run_parity_matvec(
                        src_raw_dev,
                        st.S_up_oct_by_lev[lv],
                        y_oct_up,
                        n_boxes=n_lv,
                        src_idx_dev=tgt_act_lv,
                        dst_idx_dev=self._tbox_range_dev[:n_lv],
                        accumulate=False,
                        wait_for=[evt],
                    )
                    evt = self._run_octant_butterfly_scatter(
                        y_oct_up,
                        pot[k_idx],
                        accumulate=False,
                        tgt_pos_dev=tgt_pos_lv,
                        wait_for=[evt],
                    )
                    del y_oct_up

            # 2. Compressed List 1 CSR into undifferentiated H_{deg_H}
            has_disp = st.disp_w_src_dev is not None
            box_disp_mass = None
            if has_disp:
                assert st.disp_source_factor_dev is not None
                assert st.disp_w_src_dev is not None
                ex_dm = _get_exec(
                    self,
                    queue.context,
                    ("matvec", self.dtype.str, True, False, False, False, kind, wg),
                    lambda: _make_batched_matvec_kernel(
                        val_dtype=self.dtype,
                        has_box_scale=True,
                        has_out_scale=False,
                        has_box_indices=False,
                        accumulate=False,
                        transform_kind=kind,
                        wg_size=wg,
                    ),
                )
                box_disp_mass = cla.empty(
                    queue, (plan.n_active_boxes, 1), dtype=self.dtype, allocator=alloc
                )
                evt, _ = ex_dm(
                    queue,
                    x=src_act_dev,
                    mat=st.disp_w_src_dev.reshape(1, self.n_src),
                    out=box_disp_mass,
                    box_scale=st.disp_source_factor_dev,
                    n_boxes=plan.n_active_boxes,
                    n_in=self.n_src,
                    n_out=1,
                    wait_for=[evt],
                )
                box_disp_mass = box_disp_mass.reshape(plan.n_active_boxes)

            u_H = cla.empty(
                queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc
            )
            ex_l1 = _get_exec(
                self,
                queue.context,
                ("comp_list1", self.n_src, self.n_tgt_H, self.dtype.str, has_disp, kind, wg),
                lambda: _make_compressed_list1_csr_kernel(
                    n_src=self.n_src,
                    n_tgt=self.n_tgt_H,
                    val_dtype=self.dtype,
                    has_disp=has_disp,
                    transform_kind=kind,
                    wg_size=wg,
                ),
            )
            l1_kwargs: dict[str, Any] = dict(
                src_l2=src_act_dev,
                T_cases_T=st.T_cases_T_dev,
                csr_starts=plan.csr_starts_dev,
                pair_sbox=plan.pair_sbox_dev,
                pair_case_idx=st.pair_cid_dev,
                pair_scale=st.pair_scale_dev,
                u_H=u_H,
                n_active_boxes=plan.n_active_boxes,
                n_tboxes=plan.n_tboxes,
                n_pairs_buf=max(plan.n_pairs, 1),
                n_cases=st.n_comp_cases,
                wait_for=[evt],
            )
            if has_disp:
                l1_kwargs["box_disp_mass"] = box_disp_mass
            evt, _ = ex_l1(queue, **l1_kwargs)
            if box_disp_mass is not None:
                del box_disp_mass

            if defer_decode:
                u_H.add_event(evt)
                pending_list.append(u_H)
            else:
                evt = self._decode_u_H_to_pot(
                    u_H,
                    pot[k_idx],
                    accumulate=True,
                    extra_tail_by_lev=None,
                    wait_for=[evt],
                )
                del u_H
            pot[k_idx].add_event(evt)

        if src_raw_dev is not src_act_dev:
            del src_raw_dev
        del src_act_dev

        self._pending_h_accum = pending_list if defer_decode else None
        return pot, w._stage_timing(timing_start)

    # --- Stage 3: Fused L2P + Single Octant-Folded Target Decode ---

    def eval_locals(
        self,
        level_start_target_box_nrs,
        target_boxes,
        local_exps,
    ):
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue
        actx = w._actx
        alloc = self._mem_pool
        plan = self.plan
        kind, wg = resolve_transform_kind(queue, self.config.transform)

        if self._l2p_level_starts_host is None:
            self._l2p_level_starts_host = actx.to_numpy(level_start_target_box_nrs)
            self._l2p_tgt_boxes_host = actx.to_numpy(target_boxes)
        level_starts = self._l2p_level_starts_host
        tboxes_host = self._l2p_tgt_boxes_host
        assert tboxes_host is not None

        # Precompute per-level (tgt_pos_dev, loc_ids_dev) once across all target kernels
        lev_views: list[tuple[int, cla.Array, cla.Array, cla.Array]] = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, loc_view = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_box_cache:
                lev_tboxes = tboxes_host[start:stop].astype(np.int32)
                tgt_pos = self._box_to_tgt_pos[lev_tboxes].astype(np.int32)
                valid = tgt_pos >= 0
                lev_tboxes = lev_tboxes[valid]
                tgt_pos = tgt_pos[valid]
                loc_ids = (lev_tboxes - int(tgt_lev_start_ibox)).astype(np.int32)
                self._l2p_box_cache[lev] = (
                    cla.to_device(queue, tgt_pos),
                    cla.to_device(queue, loc_ids),
                )
            tgt_pos_dev, loc_ids_dev = self._l2p_box_cache[lev]
            if int(tgt_pos_dev.size) > 0:
                lev_views.append((lev, loc_view, tgt_pos_dev, loc_ids_dev))

        ex_add = _get_exec(
            self,
            queue.context,
            ("zero_flop_l2p", self.dtype.str, kind, wg),
            lambda: _make_zero_flop_l2p_add_kernel(self.dtype, kind, wg),
        )
        ex_slice = _get_exec(
            self,
            queue.context,
            ("gather_scale_slice", self.dtype.str, kind, wg),
            lambda: _make_gather_scale_slice_kernel(self.dtype, kind, wg),
        )

        pending_in = self._pending_h_accum
        self._pending_h_accum = None
        pot = w.output_zeros()

        for k_idx, st in enumerate(self._target_states):
            if pending_in is not None:
                u_H = pending_in[k_idx]
                evt = cl.enqueue_marker(queue, wait_for=list(getattr(u_H, "events", ())))
            else:
                u_H = cla.zeros(
                    queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc
                )
                evt = cl.enqueue_marker(queue, wait_for=list(getattr(u_H, "events", ())))

            extra_tail_by_lev: dict[
                int, tuple[cla.Array, _ParitySparseMatrixDev, cla.Array]
            ] = {}
            for lev, loc_view, tgt_pos_dev, loc_ids_dev in lev_views:
                info = st.l2p_by_lev[lev]
                n_lv = int(tgt_pos_dev.size)
                n_copy = int(info["n_copy"])
                wait_loc = [evt, *getattr(loc_view, "events", ())]

                if info["is_direct_add"]:
                    evt, _ = ex_add(
                        queue,
                        local_exps=loc_view,
                        tgt_pos=tgt_pos_dev,
                        loc_idx=loc_ids_dev,
                        h_scale=info["h_scale_dev"],
                        u_H=u_H,
                        n_lev_boxes=n_lv,
                        n_loc_boxes=int(loc_view.shape[0]),
                        n_loc_coeffs=int(loc_view.shape[1]),
                        n_tboxes=plan.n_tboxes,
                        n_tgt_h=self.n_tgt_H,
                        n_copy=n_copy,
                        wait_for=wait_loc,
                    )
                else:
                    # Target derivative: gather+scale local prefix, then parity-blocked D_k into u_H
                    loc_in = cla.empty(queue, (n_lv, n_copy), dtype=self.dtype, allocator=alloc)
                    evt, _ = ex_slice(
                        queue,
                        local_exps=loc_view,
                        loc_idx=loc_ids_dev,
                        slice_scale=info["h_scale_dev"],
                        slice_out=loc_in,
                        n_lev_boxes=n_lv,
                        n_loc_boxes=int(loc_view.shape[0]),
                        n_loc_coeffs=int(loc_view.shape[1]),
                        slice_offset=0,
                        n_slice=n_copy,
                        wait_for=wait_loc,
                    )
                    evt = self._run_parity_matvec(
                        loc_in,
                        info["D_pmat"],
                        u_H,
                        n_boxes=n_lv,
                        src_idx_dev=self._tbox_range_dev[:n_lv],
                        dst_idx_dev=tgt_pos_dev,
                        accumulate=True,
                        wait_for=[evt],
                    )
                    del loc_in

                tail_pmat = info["tail_oct_pmat"]
                tail_sc_dev = info["tail_scale_dev"]
                if tail_pmat is not None and tail_sc_dev is not None:
                    n_tail = tail_pmat.n_in
                    tail_in = cla.empty(queue, (n_lv, n_tail), dtype=self.dtype, allocator=alloc)
                    evt, _ = ex_slice(
                        queue,
                        local_exps=loc_view,
                        loc_idx=loc_ids_dev,
                        slice_scale=tail_sc_dev,
                        slice_out=tail_in,
                        n_lev_boxes=n_lv,
                        n_loc_boxes=int(loc_view.shape[0]),
                        n_loc_coeffs=int(loc_view.shape[1]),
                        slice_offset=int(info["tail_offset"]),
                        n_slice=n_tail,
                        wait_for=[evt, *getattr(loc_view, "events", ())],
                    )
                    extra_tail_by_lev[lev] = (tail_in, tail_pmat, tgt_pos_dev)

            evt = self._decode_u_H_to_pot(
                u_H,
                pot[k_idx],
                accumulate=False,
                extra_tail_by_lev=extra_tail_by_lev or None,
                wait_for=[evt],
            )
            del u_H
            extra_tail_by_lev.clear()
            pot[k_idx].add_event(evt)

        return pot, w._stage_timing(timing_start)


__all__ = [
    "PDEConformingBoxcodeEngine",
    "PDEConformingConfig",
    "normalize_pde_conforming_config",
    "select_chebyshev_mode_indices",
]

# vim: filetype=pyopencl:foldmethod=marker
