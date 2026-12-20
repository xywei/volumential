# SPDX-License-Identifier: MIT
"""Configuration and kernel parsing for PDE-conforming leaf acceleration.

Defines :class:`PDEConformingConfig`, :func:`normalize_pde_conforming_config`,
and internal Sumpy kernel classification helpers for 2D/3D Laplace, Helmholtz,
Yukawa, Biharmonic, Stokeslet, Stresslet, Elasticity, and Brinkmanlet PDEs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from volumential._runtime.precision import (
    VALID_PRECISION_MODES,
    PrecisionMode,
)


@dataclass(frozen=True)
class PDEConformingConfig:
    """Configuration for PDE-conforming modal acceleration on volume FMM wranglers.

    :arg enabled: Master toggle (default ``True`` when constructing a config).
    :arg source_truncation: Modal source space inside the :math:`q^d` Chebyshev
        grid: ``"max"`` (default, source-exact), ``"euclidean"``
        (:math:`\\ell_2`-ball, opt-in for extra List 1 speedup and smaller
        tables on smooth isotropic fields), or ``"total"``.
    :arg strip_muted: If ``True`` (default), eliminate exact double-vanishing
        bubbles :math:`(-\\Delta + \\sigma)(\\Phi^2 w)` (or fourth-order
        :math:`(-\\Delta)(-\\Delta + \\sigma)(\\Phi^4 w)`) via oblique
        high-degree pivots per :math:`2^d` parity sector.
    :arg harm_deg: Degree :math:`p` of Sumpy's ``LinearPDEConformingVolumeTaylor``
        target space :math:`\\mathcal{H}_p`. For second-order PDEs it defaults
        to ``3 * q - 5`` (``q >= 3``) in 3D, which keeps the node error at the
        plain tables' for ``q >= 4`` and within about twice it at ``q = 3``
        (a smaller explicit value is honoured with a ``UserWarning``; at
        ``q = 3`` in 3D ``pde_conforming="auto"`` runs the plain tables, so
        this degree applies only when the route is requested explicitly),
        and to ``2 * q - 1`` (``q >= 6``), ``2 * q - 3``
        (``q in (4, 5)``) or ``3`` (``q == 3``) in 2D; ``1`` for ``q == 2``.
        Fourth-order PDEs default to the unaliased rank bound.
    :arg truncate_l2p: If ``False`` (default), evaluate any local-expansion
        coefficients above :math:`\\mathcal{H}_p` on device via the octant-folded
        parity matvec for machine-exact L2P parity. If ``True``, fuse only the
        prefix representable inside :math:`\\mathcal{H}_p`.
    :arg reuse_encoded_src: If ``True`` (default), reuse the Chebyshev modes
        computed in ``form_multipoles`` during ``eval_direct`` within a single
        driver-owned FMM pass.
    :arg transform: Loopty OpenCL schedule target: ``"auto"``, ``"cpu"``, or
        ``"gpu"``.
    :arg verify_reuse_encoded_src: If ``True`` (default), verify that
        ``src_weights == src_func * w`` before reusing P2M's cached Chebyshev
        modes in ``eval_direct`` when canonical weights are not guaranteed by
        the caller. Set to ``False`` (or pass ``canonical_src_weights=True`` to
        :func:`~volumential.fmm.driver.drive_volume_fmm`) to skip this check on
        the hot path.
    :arg list1_stream_threshold_bytes: Byte threshold above which compressed
        List 1 interaction tables ``T_cases_T`` stay on host and are streamed
        case-by-case via double-buffered async H2D transfers
        (``loopty.stream_batches``) instead of residing in device VRAM
        (default ``128 * 1024 * 1024``, i.e. 128 MiB).
    :arg list1_svd_tol: Relative singular-value truncation tolerance for
        adaptive orbit-level low-rank SVD compression of 3D List 1 interaction
        matrices (auto-enabled for 3D ``q >= 8``). Set to ``None`` to keep all
        List 1 cases dense (default ``1e-12``).
    :arg list1_svd_rank_ratio: Maximum factor-size ratio
        ``r_c * (n_src + n_tgt) / (n_src * n_tgt)`` below which a non-self
        3D List 1 case is stored and evaluated in low-rank factored form
        ``U_c @ V_c`` instead of dense form (default ``0.65``).
    :arg precision: Precision-adaptive execution mode: ``"fp64"`` (default,
        bit-exact with legacy behavior), ``"fp32"``, ``"fp16"`` (per-box
        rescaled IEEE-754 binary16 storage + FP32 compute), ``"mixed"``
        (FP64/Complex128 List 1 near-field + FP32/Complex64 far-field
        modal projections), or ``"auto"`` (selects minimal precision from
        ``precision_tol`` or ``quad_order``).
    :arg precision_tol: Optional target accuracy tolerance used when
        ``precision="auto"`` (passed to
        :func:`~volumential._runtime.precision.resolve_precision`).  When
        omitted, ``"auto"`` infers ``1e-5`` (``"fp32"``) for ``q <= 4`` and
        ``1e-9`` (``"fp64"``) for ``q >= 5``.
    :arg return_work_dtype: If ``True``, allocate and return output potential
        arrays in the engine's working dtype (e.g. ``float32`` / ``complex64``
        in ``"fp32"`` or ``"fp16"`` mode) instead of the wrangler's native
        ``float64`` / ``complex128`` dtype (default ``False``).
    :arg list1_stream_gemm_threshold_bytes: Per-case matrix byte threshold
        above which streamed/hybrid dense List 1 cases route to the 2D
        ``__local`` K-tiled ``pde_stream_case_list1_gemm`` kernel instead of
        the zero-barrier L2-friendly ``pde_stream_case_list1_tiled`` kernel
        (default ``16 * 1024 * 1024``, i.e. 16 MiB).
    """

    enabled: bool = True
    source_truncation: str = "max"
    strip_muted: bool = True
    harm_deg: int | None = None
    truncate_l2p: bool = False
    reuse_encoded_src: bool = True
    transform: str = "auto"
    verify_reuse_encoded_src: bool = True
    list1_stream_threshold_bytes: int = 128 * 1024 * 1024
    list1_svd_tol: float | None = 1e-12
    list1_svd_rank_ratio: float = 0.65
    precision: PrecisionMode = "fp64"
    precision_tol: float | None = None
    return_work_dtype: bool = False
    list1_stream_gemm_threshold_bytes: int = 16 * 1024 * 1024

    def __post_init__(self) -> None:
        """Validate configuration fields."""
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
        if isinstance(self.list1_stream_threshold_bytes, bool) or not isinstance(
            self.list1_stream_threshold_bytes, (int, np.integer)
        ):
            raise TypeError(
                "list1_stream_threshold_bytes must be a non-negative int, "
                f"got {type(self.list1_stream_threshold_bytes).__name__}"
            )
        if int(self.list1_stream_threshold_bytes) < 0:
            raise ValueError(
                "list1_stream_threshold_bytes must be non-negative, "
                f"got {self.list1_stream_threshold_bytes!r}"
            )
        if self.list1_svd_tol is not None:
            if isinstance(self.list1_svd_tol, (bool, np.bool_)) or not isinstance(
                self.list1_svd_tol, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    "list1_svd_tol must be a float in (0, 1) or None, "
                    f"got {type(self.list1_svd_tol).__name__}"
                )
            tol_val = float(self.list1_svd_tol)
            if not math.isfinite(tol_val) or tol_val <= 0.0 or tol_val >= 1.0:
                raise ValueError(
                    "list1_svd_tol must be finite and in (0, 1), "
                    f"got {self.list1_svd_tol!r}"
                )
        if isinstance(self.list1_svd_rank_ratio, (bool, np.bool_)) or not isinstance(
            self.list1_svd_rank_ratio, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                "list1_svd_rank_ratio must be a float in (0, 1], "
                f"got {type(self.list1_svd_rank_ratio).__name__}"
            )
        ratio_val = float(self.list1_svd_rank_ratio)
        if not math.isfinite(ratio_val) or ratio_val <= 0.0 or ratio_val > 1.0:
            raise ValueError(
                "list1_svd_rank_ratio must be finite and in (0, 1], "
                f"got {self.list1_svd_rank_ratio!r}"
            )
        if (
            not isinstance(self.precision, str)
            or self.precision not in VALID_PRECISION_MODES
        ):
            raise ValueError(
                f"unknown precision={self.precision!r}; expected one of "
                f"{sorted(VALID_PRECISION_MODES)}"
            )
        if self.precision_tol is not None:
            if isinstance(self.precision_tol, (bool, np.bool_)) or not isinstance(
                self.precision_tol, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    "precision_tol must be a positive float or None, "
                    f"got {type(self.precision_tol).__name__}"
                )
            ptol = float(self.precision_tol)
            if not math.isfinite(ptol) or ptol <= 0.0:
                raise ValueError(
                    f"precision_tol must be finite and > 0, got {self.precision_tol!r}"
                )
        if not isinstance(self.return_work_dtype, bool):
            raise TypeError(
                "return_work_dtype must be a bool, got "
                f"{type(self.return_work_dtype).__name__}"
            )
        if isinstance(self.list1_stream_gemm_threshold_bytes, bool) or not isinstance(
            self.list1_stream_gemm_threshold_bytes, (int, np.integer)
        ):
            raise TypeError(
                "list1_stream_gemm_threshold_bytes must be a non-negative int, "
                f"got {type(self.list1_stream_gemm_threshold_bytes).__name__}"
            )
        if int(self.list1_stream_gemm_threshold_bytes) < 0:
            raise ValueError(
                "list1_stream_gemm_threshold_bytes must be non-negative, "
                f"got {self.list1_stream_gemm_threshold_bytes!r}"
            )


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
        """Primary scalar PDE parameter name, if any."""
        return self.param_names[0] if self.param_names else None

    @property
    def tgt_deriv_order(self) -> int:
        """Number of target axis derivatives applied to the base kernel."""
        return len(self.tgt_axes)

    @property
    def src_deriv_order(self) -> int:
        """Number of source axis derivatives applied to the base kernel."""
        return len(self.src_axes)

    @property
    def total_deriv_order(self) -> int:
        """Total number of target plus source axis derivatives."""
        return len(self.tgt_axes) + len(self.src_axes)

    @property
    def base_parity_flip(self) -> int:
        """Axis parity flip bitmask induced by tensor kernel components."""
        mask = 0
        for comp in self.tensor_comps:
            mask ^= 1 << comp
        return mask

    @property
    def tgt_parity_flip(self) -> int:
        """Axis parity flip bitmask induced by target axis derivatives."""
        mask = 0
        for ax in self.tgt_axes:
            mask ^= 1 << ax
        return mask

    @property
    def total_parity_flip(self) -> int:
        """Axis parity flip bitmask induced by all axis derivatives."""
        mask = 0
        for ax, deg in enumerate(self.total_deriv_alpha):
            if deg & 1:
                mask ^= 1 << ax
        return mask

    @property
    def up_parity_flip(self) -> int:
        """Combined parity flip bitmask for local particular solution columns."""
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


__all__ = [
    "PDEConformingConfig",
    "normalize_pde_conforming_config",
]
