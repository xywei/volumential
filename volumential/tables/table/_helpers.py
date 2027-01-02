# SPDX-License-Identifier: MIT
"""Shared caches, constants, symbolic helpers, and dataclasses for tables."""

from __future__ import annotations

import cmath
import logging
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np


logger = logging.getLogger("NearFieldInteractionTable")


def _resolve_table_attr(name: str, default):
    """Resolve *name* on ``volumential.tables.table`` to honor monkeypatching."""
    pkg = sys.modules.get("volumential.tables.table")
    return getattr(pkg, name, default) if pkg is not None else default


def _knl_to_lambda():
    """Return active ``sumpy_kernel_to_lambda`` honoring monkeypatches."""
    return _resolve_table_attr("sumpy_kernel_to_lambda", sumpy_kernel_to_lambda)


class _BoundedCache(OrderedDict):
    """Bounded LRU dict preserving ``dict`` API (``get``, ``clear``, ``in``)."""

    def __init__(self, maxsize: int = 128) -> None:
        """Initialize an LRU cache bounded to *maxsize* entries."""
        super().__init__()
        self._maxsize = int(maxsize)

    def get(self, key, default=None):
        """Return cached value for *key*, refreshing recency, or *default*."""
        if key not in self:
            return default
        self.move_to_end(key)
        return super().__getitem__(key)

    def __setitem__(self, key, value) -> None:
        """Insert *key* -> *value* and evict oldest entries past ``_maxsize``."""
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self._maxsize:
            self.popitem(last=False)


_TABLE_BUILD_METHOD, _DUFFY_PROGRESS_STAGES = "DuffyRadial", 3
_ARITHMETIC_INVARIANT_CACHE = _BoundedCache(128)
_ORBIT_CANONICAL_CACHE = _BoundedCache(64)
_ORBIT_STRUCTURE_CACHE = _BoundedCache(128)
_ORBIT_RECONSTRUCTION_MAPS_CACHE = _BoundedCache(128)
_ONLINE_SYMMETRY_MAPS_CACHE = _BoundedCache(128)
_FUSED_DUFFY_SCHEDULE_CACHE = _BoundedCache(64)
_DUFFY_KERNEL_LAMBDA_CACHE = _BoundedCache(128)
_DUFFY_NATIVE_C_CACHE = _BoundedCache(64)
_KERNEL_REPR_CACHE: _BoundedCache = _BoundedCache(128)
_DUFFY_CHUNK_MAX_EVALS = 524_288
DUFFY_NO_FALLBACK_ENV_VAR = "VOLUMENTIAL_DUFFY_NO_FALLBACK"
DUFFY_BUILD_ROUTINGS = ("batched", "scalar", "scalar-adaptive", "scalar-fallback")
DUFFY_BUILDER_REVISION, DUFFY_ROW_SUM_WARN_TOL = 3, 1e-10
EXTERNAL_TABLE_BUILD_METHOD = "ExternalAssembly"
_DEF_2D = {1: (20, 61), 2: (32, 101), 3: (40, 121), 4: (48, 161), 5: (56, 181)}
_DEF_3D = {1: (16, 61), 2: (20, 81), 3: (28, 121), 4: (32, 141)}


def _duffy_fallback_is_disabled():
    """Return whether :data:`DUFFY_NO_FALLBACK_ENV_VAR` forbids scalar fallback."""
    v = os.environ.get(DUFFY_NO_FALLBACK_ENV_VAR)
    return v is not None and v.strip().lower() not in ("", "0", "false", "no", "off")


def kernel_global_scaling_const_to_pymbolic(kernel):
    """Return *kernel*'s global scaling constant as a :mod:`pymbolic` expression."""
    expr = kernel.get_global_scaling_const()
    free = getattr(expr, "free_symbols", None)
    if free is not None and not free:
        try:
            v = complex(expr)
        except (
            ArithmeticError, AttributeError, RuntimeError, TypeError, ValueError
        ):
            v = None
        if v is not None and cmath.isfinite(v):
            return v.real if v.imag == 0.0 else np.complex128(v)
    import sumpy.symbolic as ssym

    fn = getattr(ssym, "to_pymbolic", None)
    return fn(expr) if fn is not None else ssym.SympyToPymbolicMapper()(expr)


def _fixed_axes(axes: tuple[int, ...]):
    """Return ``(constraint, sign_eval)`` fixing tensor component *axes*."""
    return (
        lambda s, p, _a=axes: all(p[i] == i for i in _a),
        lambda s, p, _a=axes: int(np.prod([s[i] for i in _a])),
    )


def _kernel_symmetry_meta(kernel):
    """Return ``(constraint, sign_eval)`` for table-entry orbit folding."""
    if kernel is None:
        return (lambda s, p: True), (lambda s, p: 1)

    from volumential.kernels.free_space import _Component

    if isinstance(kernel, _Component):
        return _fixed_axes(kernel.tensor_axes)
    cls = kernel.__class__.__name__
    if cls in {"AxisTargetDerivative", "AxisSourceDerivative"} and hasattr(
        kernel, "inner_kernel"
    ):
        ax, (ic, isg) = int(kernel.axis), _kernel_symmetry_meta(kernel.inner_kernel)
        return (
            lambda s, p: p[ax] == ax and ic(s, p),
            lambda s, p: int(s[ax]) * int(isg(s, p)),
        )
    if cls == "DirectionalSourceDerivative":
        raw = getattr(kernel, "_volumential_source_direction", None)
        dim = int(getattr(kernel.inner_kernel, "dim", 0) or 0)
        ic, isg = _kernel_symmetry_meta(kernel.inner_kernel)
        if raw is None:
            return (
                lambda s, p: (dim <= 0 or tuple(p) == tuple(range(dim)))
                and all(int(v) == 1 for v in s),
                lambda s, p: 1,
            )
        sd = np.asarray(raw, dtype=np.float64)
        if dim > 0 and sd.shape != (dim,):
            raise ValueError(f"symmetry_source_direction shape {sd.shape}!=({dim},)")

        def _match(s, p) -> int:
            v = (sd * np.asarray(s, np.float64))[np.asarray(p, np.int32)]
            return 1 if np.allclose(v, sd) else (-1 if np.allclose(v, -sd) else 0)

        def _sg(s, p) -> int:
            if (m := _match(s, p)) == 0:
                raise RuntimeError("non-collinear directional symmetry transform")
            return m * int(isg(s, p))

        return (lambda s, p: _match(s, p) != 0 and ic(s, p)), _sg
    if hasattr(kernel, "inner_kernel"):
        return _kernel_symmetry_meta(kernel.inner_kernel)
    if hasattr(kernel, "icomp") and hasattr(kernel, "jcomp"):
        return _fixed_axes(
            tuple(
                int(getattr(kernel, a))
                for a in ("icomp", "jcomp", "kcomp")
                if hasattr(kernel, a)
            )
        )
    return (lambda s, p: True), (lambda s, p: 1)


def _kernel_requires_identity_online_symmetry_maps(kernel):
    """Return whether online source-mode symmetry maps must be identity."""
    dim = int(getattr(kernel, "dim", 0) or 0) if kernel is not None else 0
    if dim <= 0:
        return False
    ok, sg = _kernel_symmetry_meta(kernel)
    return any(
        not ok(st, pt) or int(sg(st, pt)) != 1
        for st in product((-1, 1), repeat=dim)
        for pt in permutations(range(dim))
    )


def _require_integrable_duffy_kernel(kernel):
    """Reject non-integrable/hypersingular self entries before Duffy build."""
    import sumpy.kernel as sk

    from volumential.kernels.free_space import (
        RieszPotentialKernel,
        _FractionalOffDiagonalKernel,
    )

    dcls = (
        sk.AxisTargetDerivative, sk.AxisSourceDerivative, sk.DirectionalDerivative
    )
    wraps, d_ord = set(), 0
    while hasattr(kernel, "inner_kernel"):
        wraps.add(type(kernel).__name__)
        d_ord += int(isinstance(kernel, dcls))
        kernel = kernel.inner_kernel
    if isinstance(kernel, _FractionalOffDiagonalKernel):
        raise ValueError(
            "hypersingular fractional Laplacian self entry is not Duffy-integrable; "
            "use fractional_cell_constant_table or register_external_table"
        )
    if isinstance(kernel, RieszPotentialKernel):
        rs = getattr(kernel, "s", 0.0)
        if 2 * float(rs) - d_ord <= 0:
            raise ValueError(
                f"Riesz order-{d_ord} derivative (s={rs!r}) has a non-integrable "
                "self singularity (2*s - deriv_order <= 0); use "
                "register_external_table"
            )
    if (
        isinstance(kernel, (sk.LaplaceKernel, sk.HelmholtzKernel, sk.YukawaKernel))
        and wraps & {"AxisSourceDerivative", "DirectionalSourceDerivative"}
        and wraps & {"AxisTargetDerivative", "DirectionalTargetDerivative"}
    ):
        raise ValueError(
            "mixed source/target derivatives need a distributional finite-part "
            "self entry; "
            "use register_external_table"
        )


def _is_sumpy_kernel_like(sknl):
    """Return whether *sknl* exposes the sumpy kernel expression protocol."""
    return hasattr(sknl, "get_expression") and hasattr(
        sknl, "get_global_scaling_const"
    )


def _kernel_uses_target_minus_source_displacement(kernel):
    """Return whether kernel evaluation should use ``(target - source)``."""
    return kernel is not None and _is_sumpy_kernel_like(kernel)


def _is_auto_quad_order(val):
    """Return whether *val* requests automatic Duffy quadrature orders."""
    return val is None or (isinstance(val, str) and val.strip().lower() == "auto")


def _opt_int(val, fallback: int | None) -> int | None:
    """Return *fallback* if *val* is auto, else ``int(val)``."""
    return fallback if _is_auto_quad_order(val) else int(val)


def default_duffy_quad_orders(
    dim: int, quad_order: int, *, radial_rule: str = "tanh-sinh-fast"
) -> tuple[int, int]:
    """Return order-adaptive ``(regular_quad_order, radial_quad_order)`` defaults."""
    d, q = int(dim), max(1, int(quad_order))
    if d == 1:
        reg, rad = 2, (41 if q <= 4 else max(61, 10 * q + 1))
    elif d == 2:
        reg, rad = _DEF_2D.get(q, (60, 201) if q <= 8 else (8 * q, 20 * q + 41))
    elif d == 3:
        reg, rad = _DEF_3D.get(q, (min(48, 24 + 2 * q), min(201, 101 + 10 * q)))
    else:
        reg, rad = max(20, 8 * q), max(61, 20 * q + 41)
    return (reg, min(rad, 61) if str(radial_rule) == "tanh-sinh" else rad)


@dataclass(frozen=True)
class DuffyBuildConfig:
    """Quadrature settings for one Duffy near-field table build."""

    radial_rule: str = "tanh-sinh-fast"
    regular_quad_order: object = None
    radial_quad_order: object = None
    mp_dps: int = 50

    def resolve(self, dim: int, quad_order: int) -> DuffyBuildConfig:
        """Return a concrete config with integer orders for *(dim, quad_order)*."""
        dr, dd = default_duffy_quad_orders(
            int(dim), int(quad_order), radial_rule=str(self.radial_rule)
        )
        return DuffyBuildConfig(
            str(self.radial_rule), _opt_int(self.regular_quad_order, dr),
            _opt_int(self.radial_quad_order, dd), int(self.mp_dps),
        )

    def cache_key(
        self, dim: int | None = None, quad_order: int | None = None
    ) -> tuple[str, int | None, int | None, int]:
        """Return a hashable cache key encoding the Duffy quadrature rule."""
        c = (
            self.resolve(dim, quad_order)
            if dim is not None and quad_order is not None else self
        )
        return (
            str(c.radial_rule), _opt_int(c.regular_quad_order, None),
            _opt_int(c.radial_quad_order, None), int(c.mp_dps),
        )


@dataclass(frozen=True)
class SymmetryReductionDiagnostics:
    """Symmetry-reduction counts, payload sizes, and reconstruction errors."""

    full_entry_count: int
    representative_count: int
    compression_ratio: float
    orbit_size_histogram: tuple
    sign_metadata_count: int
    negative_scale_count: int
    unreduced_payload_bytes: int
    reconstructed_payload_bytes: int
    metadata_payload_bytes: int
    max_reconstruction_error: object = None
    l2_reconstruction_error: object = None


def sumpy_kernel_to_lambda(sknl, fallback_dim=None, parameter_values=None):
    """Turn a :mod:`sumpy` kernel into a plain callable of its components."""
    if not _is_sumpy_kernel_like(sknl):
        raise TypeError("sumpy_kernel_to_lambda requires a sumpy-like kernel")
    import scipy.special as sp
    from sympy import Matrix, Symbol, lambdify, symbols

    dim = next(
        (
            int(v)
            for a in ("dim", "ambient_dim")
            if isinstance(v := getattr(sknl, a, None), (int, np.integer))
        ),
        int(fallback_dim) if fallback_dim is not None else None,
    )
    if dim is None:
        raise TypeError("Unable to determine sumpy kernel dimension.")
    args = [Symbol(f"x{i}") for i in range(dim)]
    av = Matrix(args)
    expr = (
        sknl.postprocess_at_target(
            sknl.postprocess_at_source(sknl.get_expression(args), av), av
        )
        * sknl.get_global_scaling_const()
    )
    if parameter_values:
        expr = expr.subs({
            Symbol(k): v
            for nm, v in parameter_values.items()
            for k in (str(nm), f"_spatial_constant_{nm}")
        })
    mods = [
        {
            "hankel_1": lambda o, a, n=0: sp.h1vp(o, a, n=n),
            "Hankel1": lambda o, a, n=0: sp.h1vp(o, a, n=n),
            "besselk": lambda o, a, n=0: sp.kvp(o, a, n=n),
        },
        "scipy", "numpy",
    ]
    s_args = symbols(" ".join(f"x{i}" for i in range(dim)))
    lmd = lambdify(s_args, expr, modules=mods)
    return lambda x, y=None, z=None: lmd(*(x, y, z)[:dim])


def _kernel_repr_cached(knl) -> str:
    """Return ``repr(knl)``, caching expensive symbolic kernel stringification."""
    if knl is None:
        return "None"
    try:
        key = (type(knl), knl)
        if (hit := _KERNEL_REPR_CACHE.get(key)) is not None:
            return hit
        _KERNEL_REPR_CACHE[key] = (val := repr(knl))
        return val
    except TypeError:
        return repr(knl)


def _orbit_cache_key_vecs(case_vecs) -> tuple[tuple[int, ...], ...]:
    """Convert ``interaction_case_vecs`` to a hashable nested integer tuple."""
    return tuple(tuple(int(c) for c in vec) for vec in case_vecs)


def _require_pyopencl():
    """Lazily import ``(pyopencl, pyopencl.array)`` with an install hint."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod
