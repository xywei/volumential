# SPDX-License-Identifier: MIT
"""Configuration and PDE kernel parsing for PDE-conforming leaf acceleration."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential._runtime import native_c_backend as _ncb
from volumential._runtime.precision import VALID_PRECISION_MODES, PrecisionPolicy
from volumential.fmm import list1_fold as _l1f


_VALID_TRAVERSAL_MODES = frozenset(
    {"boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"}
)
_CHOICES = (
    ("source_truncation", ("max", "euclidean", "total")),
    ("transform", ("auto", "cpu", "gpu")),
    ("precision", VALID_PRECISION_MODES),
    ("traversal_mode", _VALID_TRAVERSAL_MODES),
)
# (name, is_int, allow_none, allow_auto, lo, lo_inc, hi, hi_inc)
_NUM_SPECS: tuple[tuple[Any, ...], ...] = (
    ("harm_deg", True, True, False, 0, True, None, False),
    ("fmm_order", True, True, True, 1, True, None, False),
    ("list1_stream_threshold_bytes", True, False, False, 0, True, None, False),
    ("list1_stream_gemm_threshold_bytes", True, False, False, 0, True, None, False),
    ("list1_svd_tol", False, True, False, 0.0, False, 1.0, False),
    ("list1_svd_rank_ratio", False, False, False, 0.0, False, 1.0, True),
    ("orbit_svd_tol", False, True, True, 0.0, False, 1.0, False),
    ("list4_upsampling", False, True, True, 1.0, True, None, False),
    ("precision_tol", False, True, False, 0.0, False, None, False),
)
_PDE_SPECS: dict[str, tuple[Any, ...]] = {
    "LaplaceKernel": ("laplace", 2, 2, (), ()),
    "BiharmonicKernel": ("biharmonic", 4, 4, (), ()),
    "HelmholtzKernel": ("helmholtz", 2, 2, (("helmholtz_k_name", 0, None),), ()),
    "YukawaKernel": ("yukawa", 2, 2, (("yukawa_lambda_name", 0, None),), ()),
    "StokesletKernel": (
        "stokeslet", 4, 2, (("viscosity_mu_name", 1, 0.0),), ("icomp", "jcomp"),
    ),
    "ElasticityKernel": (
        "elasticity", 4, 2,
        (("viscosity_mu_name", 1, 0.0), ("poisson_ratio_name", 1, 1.0)),
        ("icomp", "jcomp"),
    ),
    "BrinkmanletKernel": (
        "brinkmanlet", 4, 2,
        (("viscosity_mu_name", 1, 0.0), ("darcy_impermeability_name", 1, 0.0)),
        ("icomp", "jcomp"),
    ),
    "StressletKernel": ("stresslet", 4, 1, (), ("icomp", "jcomp", "kcomp")),
}


def _check_num(
    val: Any, name: str, *, is_int: bool = False, allow_none: bool = False,
    allow_auto: bool = False, lo: float = 0.0, lo_inc: bool = False,
    hi: float | None = None, hi_inc: bool = False,
) -> None:
    """Validate bounded int/float *val* with optional ``None`` or ``'auto'``."""
    if (allow_none and val is None) or (allow_auto and val == "auto"):
        return
    if allow_auto and isinstance(val, str):
        raise ValueError(f"unknown {name}={val!r}; expected 'auto' or number")
    ok_t = (int, np.integer) if is_int else (int, float, np.integer, np.floating)
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, ok_t):
        raise TypeError(f"{name} invalid type {type(val).__name__}")
    num = int(val) if is_int else float(val)
    bad_lo = num < lo if lo_inc else num <= lo
    bad_hi = hi is not None and (num > hi if hi_inc else num >= hi)
    if (not is_int and not math.isfinite(num)) or bad_lo or bad_hi:
        raise ValueError(f"{name} out of valid range, got {val!r}")


@dataclass(frozen=True)
class PDEConformingConfig:
    """Configuration for PDE-conforming volume-FMM leaf-stage acceleration."""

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
    list1_fold: _l1f.List1Fold = "auto"
    allow_fallback: bool = True

    @property
    def effective_backend(self) -> _ncb.CPUBackend:
        """Resolved CPU execution backend (``'opencl'`` or ``'loopty-c'``)."""
        is_c = self.backend == "loopty-c" or self.use_native_c
        return "loopty-c" if is_c else "opencl"

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        for name, valid in _CHOICES:
            val = getattr(self, name)
            if not isinstance(val, str) or val not in valid:
                raise ValueError(f"unknown {name}={val!r}; expected {sorted(valid)}")
        for name, is_i, a_none, a_auto, lo, li, hi, hi_i in _NUM_SPECS:
            _check_num(
                getattr(self, name), name, is_int=is_i, allow_none=a_none,
                allow_auto=a_auto, lo=lo, lo_inc=li, hi=hi, hi_inc=hi_i,
            )
        if self.precision_policy is not None and not isinstance(
            self.precision_policy, PrecisionPolicy
        ):
            raise TypeError("precision_policy must be a PrecisionPolicy or None")
        for name in ("return_work_dtype", "use_native_c"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        ort = self.orbit_resident_tables
        if not isinstance(ort, bool) and ort != "auto":
            raise ValueError(f"orbit_resident_tables invalid: {ort!r}")
        raw_b = None if (self.use_native_c and self.backend == "opencl") else (
            self.backend
        )
        res_b = _ncb.normalize_cpu_backend(raw_b, use_native_c=self.use_native_c)
        object.__setattr__(self, "backend", res_b)
        if res_b == "loopty-c" and not _ncb.native_c_available():
            raise _ncb.NativeCUnavailableError(
                "PDEConformingConfig(backend='loopty-c') requires a C99 compiler."
            )
        fold = _l1f.validate_list1_fold(self.list1_fold)
        object.__setattr__(self, "list1_fold", fold)
        if fold is True and not self.enabled:
            raise _l1f.List1FoldUnsupportedError(
                "list1_fold=True is incompatible with enabled=False"
            )
        if fold is True and ort is False:
            raise _l1f.List1FoldUnsupportedError(
                "list1_fold=True requires orbit-resident tables"
            )


def normalize_pde_conforming_config(
    value: bool | str | PDEConformingConfig | dict[str, Any] | None,
) -> PDEConformingConfig | None:
    """Coerce ``bool | "auto" | PDEConformingConfig | dict | None`` to config."""
    if value is None or value is False:
        return None
    if value is True or value == "auto":
        return PDEConformingConfig()
    if isinstance(value, PDEConformingConfig):
        return value if value.enabled else None
    if isinstance(value, dict):
        cfg = PDEConformingConfig(**value)
        return cfg if cfg.enabled else None
    raise (ValueError if isinstance(value, str) else TypeError)(
        f"invalid pde_conforming={value!r}"
    )


def _xor_bits(axes: Sequence[int]) -> int:
    """XOR bitmask ``1 << ax`` across *axes*."""
    mask = 0
    for ax in axes:
        mask ^= 1 << ax
    return mask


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
        return _xor_bits(self.tensor_comps)

    @property
    def tgt_parity_flip(self) -> int:
        """Axis parity flip bitmask induced by target axis derivatives."""
        return _xor_bits(self.tgt_axes)

    @property
    def total_parity_flip(self) -> int:
        """Axis parity flip bitmask induced by all axis derivatives."""
        return _xor_bits(self.tgt_axes) ^ _xor_bits(self.src_axes)

    @property
    def up_parity_flip(self) -> int:
        """Combined parity flip bitmask for local particular solution columns."""
        return self.base_parity_flip ^ self.total_parity_flip


def _get_param(
    kkw: Mapping[str, Any], name: str, *, real_only: bool = False,
    forbidden: float | None = None,
) -> float | complex | None:
    """Fetch validated scalar parameter *name* from *kkw*."""
    if name not in kkw:
        return None
    raw = kkw[name]
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raw = raw.item()
    val: float | complex | None = None
    if isinstance(raw, (bool, np.bool_)):
        return None
    if isinstance(raw, (int, float, np.integer, np.floating)):
        v = float(raw)
        val = v if math.isfinite(v) else None
    elif isinstance(raw, (complex, np.complexfloating)):
        c = complex(raw)
        if math.isfinite(c.real) and math.isfinite(c.imag):
            val = float(c.real) if c.imag == 0.0 else c
    if (
        val is None or (real_only and isinstance(val, complex))
        or (forbidden is not None and val == forbidden)
    ):
        return None
    return val


def _sk_cls(sk: Any, name: str) -> Any:
    """Resolve Sumpy kernel class *name*, preferring non-deprecated alias."""
    if name.endswith("Kernel"):
        comp = getattr(sk, f"{name[:-6]}ComponentKernel", None)
        if comp is not None:
            return comp
    return getattr(sk, name, None)


def _parse_pde_kernel(
    knl: Any, kernel_extra_kwargs: dict[str, Any]
) -> _ParsedPDEKernel | None:
    """Parse *knl* as an axis-derivative wrapper around a supported Sumpy kernel."""
    import sumpy.kernel as sk

    tgt_axes, src_axes, cur = [], [], knl
    while isinstance(cur, (sk.AxisTargetDerivative, sk.AxisSourceDerivative)):
        (tgt_axes if isinstance(cur, sk.AxisTargetDerivative) else src_axes).append(
            int(cur.axis)
        )
        cur = cur.inner_kernel
    dim = int(getattr(cur, "dim", 0))
    cls_map = {
        c: spec for nm, spec in _PDE_SPECS.items()
        if (c := _sk_cls(sk, nm)) is not None
    }
    spec = cls_map.get(type(cur)) if dim in (2, 3) else None
    if spec is None:
        return None
    kind, order, power, pspecs, cattrs = spec
    tcomps = tuple(int(getattr(cur, a)) for a in cattrs)
    if any(c < 0 or c >= dim for c in tcomps):
        return None
    pnames, pvals = [], []
    for attr, real_o, forb in pspecs:
        pn = str(getattr(cur, attr))
        pv = _get_param(
            kernel_extra_kwargs, pn, real_only=bool(real_o), forbidden=forb
        )
        if pv is None:
            return None
        pnames.append(pn)
        pvals.append(pv)
    mu_v: float | complex | None = None
    nu_v: float | complex | None = None
    sigma: float | complex = 0.0
    if kind == "stresslet":
        mn = str(cur.viscosity_mu_name)
        if mn in kernel_extra_kwargs:
            if (mu_v := _get_param(kernel_extra_kwargs, mn, real_only=True)) is None:
                return None
            pnames.append(mn)
        elif any(getattr(a, "name", None) == mn for a in cur.get_args()):
            return None
    elif kind in ("helmholtz", "yukawa"):
        sigma = -(pvals[0] ** 2) if kind == "helmholtz" else (pvals[0] ** 2)
    elif kind in ("stokeslet", "elasticity", "brinkmanlet"):
        mu_v = pvals[0]
        nu_v = pvals[1] if kind == "elasticity" else None
        sigma = (pvals[1] ** 2) if kind == "brinkmanlet" else 0.0
    if isinstance(sigma, complex) and sigma.imag == 0.0:
        sigma = sigma.real
    alpha = [0] * dim
    for ax in (*tgt_axes, *src_axes):
        alpha[ax] += 1
    return _ParsedPDEKernel(
        knl, cur, kind, order, power, dim, sigma, tuple(pnames), tcomps, mu_v, nu_v,
        tuple(tgt_axes), tuple(src_axes), tuple(alpha), (-1.0) ** len(src_axes),
    )


def select_fmm_order(
    tol: float, dim: int, kernel: Any = None, *,
    kernel_extra_kwargs: Mapping[str, Any] | None = None,
    box_extent: float | None = None, extra_order: int = 0,
    min_order: int = 3, max_order: int = 18,
) -> int:
    """Return calibrated minimal far-field FMM expansion order for target *tol*."""
    _check_num(tol, "tol", hi=1.0)
    _check_num(dim, "dim", is_int=True, lo=2, lo_inc=True, hi=3, hi_inc=True)
    _check_num(extra_order, "extra_order", is_int=True, lo_inc=True)
    _check_num(min_order, "min_order", is_int=True, lo=1, lo_inc=True)
    _check_num(max_order, "max_order", is_int=True, lo=int(min_order), lo_inc=True)
    _check_num(box_extent, "box_extent", allow_none=True)
    dim_i, min_i, max_i, tol_f = int(dim), int(min_order), int(max_order), float(tol)
    c0, rho = (0.10, 0.21) if dim_i == 2 else (0.14, 0.235)
    base = (
        min_i if tol_f >= c0
        else max(min_i, math.ceil(math.log(tol_f / c0) / math.log(rho)))
    )
    d_ex = p_ex = h_ex = 0
    if kernel is not None:
        kkw = dict(kernel_extra_kwargs or {})
        for knl in (kernel if isinstance(kernel, (list, tuple)) else (kernel,)):
            if (pk := _parse_pde_kernel(knl, kkw)) is not None:
                d_ex = max(d_ex, pk.total_deriv_order)
                p_ex = max(p_ex, int(pk.pde_order >= 4))
                if (
                    pk.pde_kind == "helmholtz" and pk.param_name
                    and (kv := _get_param(kkw, pk.param_name)) is not None
                    and (k_osc := abs(complex(kv).real)) > 0.0
                ):
                    h_b = 0.25 if box_extent is None else float(box_extent)
                    kap = 0.5 * math.sqrt(dim_i) * k_osc * h_b
                    l10 = max(1.0, -math.log10(tol_f))
                    term = 1.05 * kap + 0.8 * math.sqrt(l10) * (kap ** (1 / 3))
                    h_ex = max(h_ex, math.ceil(term))
            else:
                cur, dc = knl, 0
                while hasattr(cur, "inner_kernel"):
                    dc, cur = dc + 1, cur.inner_kernel
                d_ex = max(d_ex, dc)
    return max(min_i, min(max_i, base + d_ex + p_ex + h_ex + int(extra_order)))


def select_list4_upsampling(tol: float, dim: int = 3) -> float:
    """Return tolerance-adaptive List 4 upsampling factor in ``[1.0, 1.5]``."""
    _check_num(tol, "tol", hi=1.0)
    _check_num(dim, "dim", is_int=True, lo=2, lo_inc=True, hi=3, hi_inc=True)
    return 1.0 if float(tol) >= 1e-3 else (1.25 if float(tol) >= 1e-5 else 1.5)


def resolve_orbit_svd_tol(
    orbit_svd_tol: float | Literal["auto"] | None, *, precision_mode: str,
    precision_tol: float | None = None, list1_svd_tol: float | None = 1e-12,
    dim: int = 3, quad_order: int = 6, device_kind: str = "auto",
    orbit_resident: bool = False,
) -> float | None:
    """Resolve effective Orbit-SVD singular-value truncation tolerance."""
    if orbit_svd_tol is None:
        return None
    if orbit_svd_tol != "auto":
        _check_num(orbit_svd_tol, "orbit_svd_tol", allow_auto=True, hi=1.0)
        return float(orbit_svd_tol)
    if (
        list1_svd_tol is None or int(dim) != 3
        or (device_kind == "cpu" and orbit_resident and precision_mode != "fp16")
    ):
        return None
    q_i = int(quad_order)
    if precision_tol is not None:
        _check_num(precision_tol, "precision_tol")
        ad = min(max(0.1 * float(precision_tol), 1e-15), 0.1)
        return ad if (q_i >= 8 or (q_i >= 4 and ad >= 1e-7)) else None
    if precision_mode in ("fp16", "fp32"):
        return (1e-4 if precision_mode == "fp16" else 1e-6) if q_i >= 4 else None
    return float(list1_svd_tol) if q_i >= 8 else None


__all__ = [
    "PDEConformingConfig", "normalize_pde_conforming_config",
    "resolve_orbit_svd_tol", "select_fmm_order", "select_list4_upsampling",
]
