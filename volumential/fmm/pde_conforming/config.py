# SPDX-License-Identifier: MIT
"""Configuration and PDE kernel parsing for PDE-conforming leaf acceleration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np

from volumential._runtime.native_c_backend import (
    CPUBackend,
    NativeCUnavailableError,
    native_c_available,
    normalize_cpu_backend,
)
from volumential._runtime.precision import (
    VALID_PRECISION_MODES,
    PrecisionPolicy,
)
from volumential.fmm.list1_fold import (
    List1Fold,
    List1FoldUnsupportedError,
    validate_list1_fold,
)

#: Valid traversal modes accepted by :class:`PDEConformingConfig`.
_VALID_TRAVERSAL_MODES: frozenset[str] = frozenset(
    {"boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"}
)


def _validate_nonneg_int(val: Any, name: str, *, allow_none: bool = False) -> None:
    if allow_none and val is None:
        return
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        kind = "an int or None" if allow_none else "a non-negative int"
        raise TypeError(f"{name} must be {kind}, got {type(val).__name__}")
    if int(val) < 0:
        raise ValueError(f"{name} must be non-negative, got {val!r}")


def _validate_float_range(
    val: Any,
    name: str,
    *,
    allow_none: bool = False,
    upper: float | None = None,
    upper_inclusive: bool = False,
) -> None:
    if allow_none and val is None:
        return
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a float, got {type(val).__name__}")
    f = float(val)
    too_high = upper is not None and (f > upper if upper_inclusive else f >= upper)
    if not math.isfinite(f) or f <= 0.0 or too_high:
        raise ValueError(f"{name} out of valid range, got {val!r}")


@dataclass(frozen=True)
class PDEConformingConfig:
    """Configuration for PDE-conforming volume-FMM leaf-stage acceleration.

    :arg enabled: Master toggle for PDE-conforming leaf acceleration.
    :arg source_truncation: Chebyshev modal truncation on source boxes:
        ``"max"`` (full :math:`q^d` tensor box), ``"euclidean"`` (spherical
        ``sum(m_i^2) <= (q-1)^2``), or ``"total"`` (simplex ``sum(m_i) <= q-1``).
    :arg harm_deg: Degree :math:`p` of the undifferentiated
        ``LinearPDEConformingVolumeTaylorLocalExpansion`` target space
        :math:`\\mathcal{H}_p`. ``None`` selects the tested default.
    :arg strip_muted: Strip exact zero-boundary muted bubbles before List 1.
        This only saves work: up to rounding and SVD truncation the potential
        is that of ``strip_muted=False``, except for fourth-order PDEs in 3D.
    :arg fuse_l2p: Fuse L2P into the same :math:`\\mathcal{H}_p` vector as List 1.
    :arg truncate_l2p: Drop local-expansion modes outside :math:`\\mathcal{H}_p`.
    :arg reuse_encoded_src: Reuse P2M Chebyshev source modes in List 1.
    :arg verify_reuse_encoded_src: Verify cached source modes match List 1 input.
    :arg fallback_on_unsupported: Fall back to standard path if unsupported.
    :arg transform: Loopty schedule target: ``"auto"``, ``"cpu"``, or ``"gpu"``.
    :arg list1_stream_threshold_bytes: Host-stream List 1 tables above this size.
    :arg list1_svd_tol: Relative truncation tolerance for Wave-8a orbit SVD, or ``None``.
    :arg list1_svd_rank_ratio: Max low-rank-to-dense ratio to accept SVD compression.
    :arg orbit_svd_tol: Tolerance-adaptive Orbit-SVD truncation threshold for
        canonical :math:`B_d` orbits: ``"auto"`` (derives a conservative fraction
        of ``precision_tol`` / precision tier when profitable, falling back to
        ``list1_svd_tol`` in default FP64), an explicit float in ``(0, 1)``, or
        ``None`` to disable Orbit-SVD.
    :arg fmm_order: Optional far-field expansion order hint for
        :func:`~volumential.fmm.driver.make_volume_fmm_wrangler`: ``"auto"``
        (select via :func:`select_fmm_order`), a positive ``int``, or ``None``.
    :arg list4_upsampling: Optional List 4 upsampling hint for
        :func:`~volumential.fmm.driver.make_volume_fmm_wrangler`: ``"auto"``
        (select via :func:`select_list4_upsampling`), a float ``>= 1``, or ``None``.
    :arg precision: Leaf precision policy (``"fp64"``, ``"fp32"``, ``"fp16"``,
        ``"fp16_mixed"``, ``"mixed"``, ``"auto"``).
    :arg precision_tol: Target accuracy tolerance for ``precision="auto"``.
    :arg precision_policy: Optional :class:`~volumential._runtime.precision.PrecisionPolicy`
        overriding auto thresholds and dynamic-range fallback bounds.
    :arg return_work_dtype: Keep outputs in narrow work dtype for ``fp32``/``fp16``.
    :arg list1_stream_gemm_threshold_bytes: L2 cache threshold for streamed GEMM path.
    :arg traversal_mode: Traversal strategy for List 1 setup: ``"boxtree"``
        (default, backwards-compatible), ``"auto"``, ``"implicit_morton"``,
        ``"dual_tree"``, or ``"explicit_csr"``.
    :arg orbit_resident_tables: Keep only compact canonical :math:`B_d` (or
        :math:`\\mathbb{Z}_2^d`) orbit tables resident on device instead of
        expanding all interaction cases (up to 139 in 3D). ``"auto"`` enables
        orbit-resident tables automatically in 3D when adaptive/multi-level
        trees exceed 27 unique cases; ``True`` forces orbit-resident tables in
        2D and 3D; ``False`` always expands per-case tables.
    :arg backend: Execution backend for CPU List 1 evaluation: ``"opencl"``
        (default) or ``"loopty-c"`` (compiled Loopty Native-C AVX-512 kernels
        bypassing PoCL OpenCL).
    :arg use_native_c: Convenience boolean selecting ``backend="loopty-c"``
        when ``backend`` is left at its default.
    :arg list1_fold: Let neighbours that are mirror images of each other share
        one matrix product in List 1 (:mod:`volumential.fmm.list1_fold`).
        ``True`` works with both backends and needs orbit-resident tables and a
        precision other than fp16; it raises where one of them is missing.
        ``"auto"`` folds where it was measured to be faster, in 3D with
        ``backend="loopty-c"``. It keeps the unfolded path with
        ``backend="opencl"``, where the fold is not timed on a GPU yet, and
        where ``list1_stream_threshold_bytes`` is below 1024, which forces
        streamed tables.
        ``False`` never folds.
    :arg allow_fallback: Use the plain tables where the compressed near field
        does not support the problem. ``False`` raises
        :class:`~volumential.fmm.near_field_selection.NearFieldUnsupportedError`
        instead.
    """

    enabled: bool = True
    source_truncation: str = "max"
    harm_deg: int | None = None
    strip_muted: bool = True
    fuse_l2p: bool = True
    truncate_l2p: bool = False
    reuse_encoded_src: bool = True
    verify_reuse_encoded_src: bool = True
    fallback_on_unsupported: bool = True
    transform: str = "auto"
    list1_stream_threshold_bytes: int = 128 * 1024 * 1024
    list1_svd_tol: float | None = 1e-12
    list1_svd_rank_ratio: float = 0.65
    orbit_svd_tol: float | Literal["auto"] | None = "auto"
    fmm_order: int | Literal["auto"] | None = None
    list4_upsampling: float | Literal["auto"] | None = None
    precision: str = "fp64"
    precision_tol: float | None = None
    precision_policy: PrecisionPolicy | None = None
    return_work_dtype: bool = False
    list1_stream_gemm_threshold_bytes: int = 16 * 1024 * 1024
    traversal_mode: Literal[
        "boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"
    ] = "boxtree"
    orbit_resident_tables: bool | Literal["auto"] = "auto"
    backend: Literal["opencl", "loopty-c"] = "opencl"
    use_native_c: bool = False
    list1_fold: List1Fold = "auto"
    allow_fallback: bool = True

    @property
    def effective_backend(self) -> CPUBackend:
        """Resolved CPU execution backend (``'opencl'`` or ``'loopty-c'``)."""
        if self.backend == "loopty-c" or self.use_native_c:
            return "loopty-c"
        return "opencl"

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        if self.source_truncation not in ("max", "euclidean", "total"):
            raise ValueError(
                f"unknown source_truncation={self.source_truncation!r}; expected 'max', 'euclidean', or 'total'"
            )
        if self.transform not in ("auto", "cpu", "gpu"):
            raise ValueError(f"unknown transform={self.transform!r}; expected 'auto', 'cpu', or 'gpu'")
        _validate_nonneg_int(self.harm_deg, "harm_deg", allow_none=True)
        _validate_nonneg_int(self.list1_stream_threshold_bytes, "list1_stream_threshold_bytes")
        _validate_float_range(self.list1_svd_tol, "list1_svd_tol", allow_none=True, upper=1.0)
        _validate_float_range(self.list1_svd_rank_ratio, "list1_svd_rank_ratio", upper=1.0, upper_inclusive=True)
        if self.orbit_svd_tol is not None and self.orbit_svd_tol != "auto":
            if isinstance(self.orbit_svd_tol, str):
                raise ValueError(
                    f"unknown orbit_svd_tol={self.orbit_svd_tol!r}; expected 'auto', a float in (0, 1), or None"
                )
            _validate_float_range(self.orbit_svd_tol, "orbit_svd_tol", upper=1.0)
        if self.fmm_order is not None and self.fmm_order != "auto":
            if isinstance(self.fmm_order, str):
                raise ValueError(
                    f"unknown fmm_order={self.fmm_order!r}; expected 'auto', a positive int, or None"
                )
            if isinstance(self.fmm_order, bool) or not isinstance(
                self.fmm_order, (int, np.integer)
            ):
                raise TypeError(
                    f"fmm_order must be an int, 'auto', or None, got {type(self.fmm_order).__name__}"
                )
            if int(self.fmm_order) < 1:
                raise ValueError(f"fmm_order must be >= 1, got {self.fmm_order!r}")
        if self.list4_upsampling is not None and self.list4_upsampling != "auto":
            if isinstance(self.list4_upsampling, str):
                raise ValueError(
                    f"unknown list4_upsampling={self.list4_upsampling!r}; "
                    "expected 'auto', a float >= 1, or None"
                )
            if isinstance(self.list4_upsampling, (bool, np.bool_)) or not isinstance(
                self.list4_upsampling, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    f"list4_upsampling must be a float >= 1, 'auto', or None, "
                    f"got {type(self.list4_upsampling).__name__}"
                )
            l4_f = float(self.list4_upsampling)
            if not math.isfinite(l4_f) or l4_f < 1.0:
                raise ValueError(
                    f"list4_upsampling must be a finite number >= 1, got {self.list4_upsampling!r}"
                )
        if not isinstance(self.precision, str) or self.precision not in VALID_PRECISION_MODES:
            raise ValueError(
                f"unknown precision={self.precision!r}; expected one of {sorted(VALID_PRECISION_MODES)}"
            )
        _validate_float_range(self.precision_tol, "precision_tol", allow_none=True)
        if self.precision_policy is not None and not isinstance(
            self.precision_policy, PrecisionPolicy
        ):
            raise TypeError(
                f"precision_policy must be a PrecisionPolicy or None, "
                f"got {type(self.precision_policy).__name__}"
            )
        if not isinstance(self.return_work_dtype, bool):
            raise TypeError(f"return_work_dtype must be a bool, got {type(self.return_work_dtype).__name__}")
        _validate_nonneg_int(self.list1_stream_gemm_threshold_bytes, "list1_stream_gemm_threshold_bytes")
        if (
            not isinstance(self.traversal_mode, str)
            or self.traversal_mode not in _VALID_TRAVERSAL_MODES
        ):
            raise ValueError(
                f"unknown traversal_mode={self.traversal_mode!r}; expected one of "
                f"{sorted(_VALID_TRAVERSAL_MODES)}"
            )
        if (
            not isinstance(self.orbit_resident_tables, bool)
            and self.orbit_resident_tables != "auto"
        ):
            raise ValueError(
                f"orbit_resident_tables must be a bool or 'auto', got {self.orbit_resident_tables!r}"
            )
        if not isinstance(self.use_native_c, bool):
            raise TypeError(
                f"use_native_c must be a bool, got {type(self.use_native_c).__name__}"
            )
        resolved_backend = normalize_cpu_backend(
            None if (self.use_native_c and self.backend == "opencl") else self.backend,
            use_native_c=self.use_native_c,
        )
        object.__setattr__(self, "backend", resolved_backend)
        if resolved_backend == "loopty-c" and not native_c_available():
            raise NativeCUnavailableError(
                "PDEConformingConfig(backend='loopty-c') requires a working C99 compiler; "
                "install gcc/clang or use backend='opencl'."
            )
        object.__setattr__(self, "list1_fold", validate_list1_fold(self.list1_fold))
        if self.list1_fold is True:
            if not self.enabled:
                raise List1FoldUnsupportedError(
                    "list1_fold=True has no effect with enabled=False"
                )
            if self.orbit_resident_tables is False:
                raise List1FoldUnsupportedError(
                    "list1_fold=True needs orbit-resident tables; leave "
                    "orbit_resident_tables at 'auto' or set it to True"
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
            f"unknown pde_conforming={value!r}; expected 'auto', bool, PDEConformingConfig, dict, or None"
        )
    raise TypeError(
        f"pde_conforming must be 'auto', a bool, PDEConformingConfig, dict, or None; got {type(value).__name__}"
    )


@dataclass(frozen=True)
class _ParsedPDEKernel:
    """Unwrapped axis-derivative descriptor for a supported PDE kernel."""

    kernel: Any
    base_kernel: Any
    pde_kind: str
    pde_order: int
    base_power: int
    dim: int
    sigma: float | complex
    param_names: tuple[str, ...]
    tensor_comps: tuple[int, ...]
    mu: float | complex | None
    nu: float | complex | None
    tgt_axes: tuple[int, ...]
    src_axes: tuple[int, ...]
    total_deriv_alpha: tuple[int, ...]
    deriv_sign: float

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


def _get_param(
    kkw: dict[str, Any], name: str, *, real_only: bool = False, forbidden: float | None = None
) -> float | complex | None:
    if name not in kkw:
        return None
    val = _as_scalar_param(kkw[name])
    if val is None or (real_only and isinstance(val, complex)):
        return None
    if forbidden is not None and val == forbidden:
        return None
    return val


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
    while isinstance(cur, (AxisTargetDerivative, AxisSourceDerivative)):
        (tgt_axes if isinstance(cur, AxisTargetDerivative) else src_axes).append(int(cur.axis))
        cur = cur.inner_kernel

    dim = int(getattr(cur, "dim", 0))
    if dim not in (2, 3):
        return None

    sigma: float | complex = 0.0
    param_names: tuple[str, ...] = ()
    tensor_comps: tuple[int, ...] = ()
    mu_val: float | complex | None = None
    nu_val: float | complex | None = None
    cls = type(cur)

    if cls is LaplaceKernel:
        pde_kind, pde_order, base_power = "laplace", 2, 2
    elif cls is HelmholtzKernel:
        k_name = str(cur.helmholtz_k_name)
        k_val = _get_param(kernel_extra_kwargs, k_name)
        if k_val is None:
            return None
        pde_kind, pde_order, base_power, sigma, param_names = "helmholtz", 2, 2, -(k_val * k_val), (k_name,)
    elif cls is YukawaKernel:
        lam_name = str(cur.yukawa_lambda_name)
        lam_val = _get_param(kernel_extra_kwargs, lam_name)
        if lam_val is None:
            return None
        pde_kind, pde_order, base_power, sigma, param_names = "yukawa", 2, 2, lam_val * lam_val, (lam_name,)
    elif cls is BiharmonicKernel:
        pde_kind, pde_order, base_power = "biharmonic", 4, 4
    elif cls is StokesletKernel:
        mu_name = str(cur.viscosity_mu_name)
        mu_val = _get_param(kernel_extra_kwargs, mu_name, real_only=True, forbidden=0.0)
        if mu_val is None:
            return None
        pde_kind, pde_order, base_power, param_names = "stokeslet", 4, 2, (mu_name,)
        tensor_comps = (int(cur.icomp), int(cur.jcomp))
    elif cls is ElasticityKernel:
        mu_name, nu_name = str(cur.viscosity_mu_name), str(cur.poisson_ratio_name)
        mu_val = _get_param(kernel_extra_kwargs, mu_name, real_only=True, forbidden=0.0)
        nu_val = _get_param(kernel_extra_kwargs, nu_name, real_only=True, forbidden=1.0)
        if mu_val is None or nu_val is None:
            return None
        pde_kind, pde_order, base_power, param_names = "elasticity", 4, 2, (mu_name, nu_name)
        tensor_comps = (int(cur.icomp), int(cur.jcomp))
    elif cls is StressletKernel:
        mu_name = str(cur.viscosity_mu_name)
        if mu_name in kernel_extra_kwargs:
            mu_val = _get_param(kernel_extra_kwargs, mu_name, real_only=True)
            if mu_val is None:
                return None
            param_names = (mu_name,)
        elif any(getattr(a, "name", None) == mu_name for a in cur.get_args()):
            return None
        pde_kind, pde_order, base_power = "stresslet", 4, 1
        tensor_comps = (int(cur.icomp), int(cur.jcomp), int(cur.kcomp))
    elif cls is BrinkmanletKernel:
        mu_name, k_name = str(cur.viscosity_mu_name), str(cur.darcy_impermeability_name)
        mu_val = _get_param(kernel_extra_kwargs, mu_name, real_only=True, forbidden=0.0)
        k_val = _get_param(kernel_extra_kwargs, k_name, real_only=True, forbidden=0.0)
        if mu_val is None or k_val is None:
            return None
        pde_kind, pde_order, base_power, sigma, param_names = "brinkmanlet", 4, 2, k_val * k_val, (mu_name, k_name)
        tensor_comps = (int(cur.icomp), int(cur.jcomp))
    else:
        return None

    if any(c < 0 or c >= dim for c in tensor_comps):
        return None

    # The square of a purely imaginary parameter is real; the bases then work in
    # real arithmetic.
    if isinstance(sigma, complex) and sigma.imag == 0.0:
        sigma = sigma.real

    alpha = [0] * dim
    for ax in (*tgt_axes, *src_axes):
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


def select_fmm_order(
    tol: float,
    dim: int,
    kernel: Any = None,
    *,
    kernel_extra_kwargs: Mapping[str, Any] | None = None,
    box_extent: float | None = None,
    extra_order: int = 0,
    min_order: int = 3,
    max_order: int = 18,
) -> int:
    """Return a calibrated minimal far-field FMM expansion order for target *tol*.

    Calibrated empirically against 2D and 3D well-separated boxtree volume FMM
    truncation error so the achieved relative :math:`L^2` error meets
    ``<= tol`` with a safety margin for near-field / mixed-precision budgets:

    - In 3D Laplace/Yukawa: ``tol=1e-2`` maps to ``p=3``, ``tol=1e-3`` to
      ``p=4``, ``tol=1e-5`` to ``p=7``, ``tol=1e-9`` to ``p=13``, and
      ``tol=1e-12`` to ``p=18`` (clamped to ``[min_order, max_order]``).
    - In 2D Laplace/Yukawa: ``tol=1e-2`` maps to ``p=3``, ``tol=1e-5`` to
      ``p=6``, ``tol=1e-9`` to ``p=12``, and ``tol=1e-12`` to ``p=16``.
    - For oscillatory Helmholtz kernels, adds a Rokhlin excess-bandwidth term
      proportional to the electrical half-diameter
      :math:`\\kappa = (\\sqrt{d}/2) |\\operatorname{Re}(k)| h`.
    - For axis-derivative or 4th-order PDE kernels, adds the derivative order
      (and ``+1`` for 4th-order base kernels) so differentiated local
      expansions preserve accuracy.

    :arg tol: Requested relative :math:`L^2` tolerance in ``(0, 1)``.
    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg kernel: Optional ``sumpy.kernel.Kernel`` or sequence of target kernels.
    :arg kernel_extra_kwargs: Optional mapping of kernel parameters (e.g.
        ``{"k": k}`` for Helmholtz).
    :arg box_extent: Characteristic List 2 box side length :math:`h` used for
        Helmholtz wavenumber adjustment (defaults to ``0.25`` when omitted).
    :arg extra_order: Additional non-negative order margin added on top of the
        calibrated estimate.
    :arg min_order: Lower clamp on the returned order (default ``3``).
    :arg max_order: Upper clamp on the returned order (default ``18``).
    :returns: Calibrated integer multipole/local expansion order.
    """
    _validate_float_range(tol, "tol", upper=1.0)
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
        raise TypeError(f"dim must be an int, got {type(dim).__name__}")
    dim_i = int(dim)
    if dim_i not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim_i}")
    _validate_nonneg_int(extra_order, "extra_order")
    _validate_nonneg_int(min_order, "min_order")
    _validate_nonneg_int(max_order, "max_order")
    min_i, max_i = int(min_order), int(max_order)
    if min_i < 1:
        raise ValueError(f"min_order must be >= 1, got {min_i}")
    if max_i < min_i:
        raise ValueError(f"max_order ({max_i}) must be >= min_order ({min_i})")
    if box_extent is not None:
        _validate_float_range(box_extent, "box_extent")

    tol_f = float(tol)
    # Empirical well-separated 1-box FMM decay: rel_l2(p) <= c0 * rho^p
    # calibrated with ~2x safety margin across smooth and oscillatory sources.
    c0, rho = (0.10, 0.21) if dim_i == 2 else (0.14, 0.235)
    if tol_f >= c0:
        base_order = min_i
    else:
        base_order = max(min_i, math.ceil(math.log(tol_f / c0) / math.log(rho)))

    deriv_extra = 0
    pde_extra = 0
    helm_extra = 0
    if kernel is not None:
        kkw = dict(kernel_extra_kwargs) if kernel_extra_kwargs is not None else {}
        knls: Sequence[Any] = (
            kernel
            if isinstance(kernel, (list, tuple))
            else (kernel,)
        )
        for knl in knls:
            pk = _parse_pde_kernel(knl, kkw)
            if pk is not None:
                deriv_extra = max(deriv_extra, pk.total_deriv_order)
                if pk.pde_order >= 4:
                    pde_extra = max(pde_extra, 1)
                if pk.pde_kind == "helmholtz" and pk.param_name is not None:
                    k_val = _get_param(kkw, pk.param_name)
                    if k_val is not None:
                        k_osc = abs(complex(k_val).real)
                        if k_osc > 0.0:
                            h_box = 0.25 if box_extent is None else float(box_extent)
                            kappa = 0.5 * math.sqrt(float(dim_i)) * k_osc * h_box
                            log10_inv = max(1.0, -math.log10(tol_f))
                            # Rokhlin excess-bandwidth estimate for oscillatory boxes
                            helm_extra = max(
                                helm_extra,
                                math.ceil(
                                    1.05 * kappa
                                    + 0.8 * math.sqrt(log10_inv) * (kappa ** (1.0 / 3.0))
                                ),
                            )
            else:
                # Fallback for kernels outside _parse_pde_kernel: count derivative wrappers
                cur = knl
                d_cnt = 0
                while hasattr(cur, "inner_kernel"):
                    d_cnt += 1
                    cur = cur.inner_kernel
                deriv_extra = max(deriv_extra, d_cnt)

    order = base_order + deriv_extra + pde_extra + helm_extra + int(extra_order)
    return max(min_i, min(max_i, int(order)))


def select_list4_upsampling(tol: float, dim: int = 3) -> float:
    """Return a tolerance-adaptive List 4 upsampling factor in ``[1.0, 1.5]``.

    At relaxed tolerances (``tol >= 1e-3``, e.g. ``fp16_mixed``), bare
    quadrature nodes (``1.0``) already achieve ``< 5e-5`` relative :math:`L^2`
    accuracy on graded 3D trees while cutting List 4 source counts by
    :math:`1.5^3 = 3.375\\times`. At intermediate tolerances
    (``1e-5 <= tol < 1e-3``, e.g. ``fp32``), ``1.25`` delivers ``< 5e-6`` error
    with :math:`1.73\\times` fewer upsampled points. Tighter tolerances retain
    the full ``1.5`` factor.

    :arg tol: Requested relative :math:`L^2` tolerance in ``(0, 1)``.
    :arg dim: Spatial dimension (``2`` or ``3``).
    :returns: Upsampling factor (``1.0``, ``1.25``, or ``1.5``).
    """
    _validate_float_range(tol, "tol", upper=1.0)
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
        raise TypeError(f"dim must be an int, got {type(dim).__name__}")
    if int(dim) not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    tol_f = float(tol)
    if tol_f >= 1e-3:
        return 1.0
    if tol_f >= 1e-5:
        return 1.25
    return 1.5


def resolve_orbit_svd_tol(
    orbit_svd_tol: float | Literal["auto"] | None,
    *,
    precision_mode: str,
    precision_tol: float | None = None,
    list1_svd_tol: float | None = 1e-12,
    dim: int = 3,
    quad_order: int = 6,
    device_kind: str = "auto",
    orbit_resident: bool = False,
) -> float | None:
    """Resolve the effective Orbit-SVD singular-value truncation tolerance.

    Maps ``orbit_svd_tol="auto"`` to a conservative fraction of the requested
    tolerance (``0.1 * precision_tol``) or precision tier so canonical
    :math:`B_3` orbit matrices compress automatically whenever rank truncation
    is FLOP-profitable, while preserving exact backward compatibility with
    ``list1_svd_tol`` in default FP64 runs.

    On CPU with orbit-resident tables in ``fp32``/``fp64``, the fused
    single-pass CSR kernel outperforms unfused per-case SVD passes unless rank
    reduction is extreme (``fp16`` tier) or the caller supplies an explicit
    float ``orbit_svd_tol``. On GPU, tiled two-stage Orbit-SVD wins across
    ``fp64`` (``q >= 8``), ``fp32``, and ``fp16`` tiers.

    :arg orbit_svd_tol: Config setting (``"auto"``, explicit float in ``(0, 1)``,
        or ``None`` to disable).
    :arg precision_mode: Resolved precision mode (``"fp64"``, ``"fp32"``,
        ``"fp16"``, or ``"mixed"``).
    :arg precision_tol: Optional target accuracy tolerance.
    :arg list1_svd_tol: Legacy ``PDEConformingConfig.list1_svd_tol`` setting.
    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg quad_order: 1D Gauss--Legendre quadrature order per box axis.
    :arg device_kind: Target device class (``"cpu"``, ``"gpu"``, or ``"auto"``).
    :arg orbit_resident: Whether canonical orbit-resident tables are active.
    :returns: Effective relative singular-value cutoff, or ``None`` if disabled.
    """
    if orbit_svd_tol is None:
        return None
    if orbit_svd_tol != "auto":
        if isinstance(orbit_svd_tol, str):
            raise ValueError(
                f"unknown orbit_svd_tol={orbit_svd_tol!r}; expected 'auto', float, or None"
            )
        _validate_float_range(orbit_svd_tol, "orbit_svd_tol", upper=1.0)
        return float(orbit_svd_tol)

    # Preserve explicit list1_svd_tol=None opt-out when orbit_svd_tol="auto".
    if list1_svd_tol is None:
        return None

    dim_i, q_i = int(dim), int(quad_order)
    if dim_i != 3:
        return None

    # On CPU with orbit-resident tables, fp32/fp64 runs execute the fused
    # single-pass CSR kernel, which beats unfused two-stage SVD unless the
    # tier is fp16 (already step-by-step with very low rank).
    if device_kind == "cpu" and orbit_resident and precision_mode != "fp16":
        return None

    if precision_tol is not None:
        _validate_float_range(precision_tol, "precision_tol")
        tol_f = float(precision_tol)
        # Conservative 0.1x fraction of target tolerance so Orbit-SVD error
        # remains a minor part of the total solver error budget.
        adaptive = min(max(0.1 * tol_f, 1e-15), 0.1)
        if q_i >= 8:
            return adaptive
        if q_i >= 4 and adaptive >= 1e-7:
            return adaptive
        return None

    if precision_mode == "fp16":
        return 1e-4 if q_i >= 4 else None
    if precision_mode == "fp32":
        return 1e-6 if q_i >= 4 else None
    # Default FP64 / mixed without explicit precision_tol: preserve Wave-8a rule.
    if q_i >= 8:
        return float(list1_svd_tol)
    return None


__all__ = [
    "PDEConformingConfig",
    "normalize_pde_conforming_config",
    "resolve_orbit_svd_tol",
    "select_fmm_order",
    "select_list4_upsampling",
]
