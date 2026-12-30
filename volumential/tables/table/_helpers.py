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


def _resolve_table_attr(name: str, default):
    """Resolve *name* on ``volumential.tables.table`` to honor monkeypatching."""
    pkg = sys.modules.get("volumential.tables.table")
    return getattr(pkg, name, default) if pkg is not None else default


logger = logging.getLogger("NearFieldInteractionTable")


class _BoundedCache(OrderedDict):
    """Bounded LRU dict preserving ``dict`` API (``get``, ``clear``, ``in``)."""

    def __init__(self, maxsize: int = 128) -> None:
        super().__init__()
        self._maxsize = int(maxsize)

    def get(self, key, default=None):
        if key in self:
            self.move_to_end(key)
            return super().__getitem__(key)
        return default

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self._maxsize:
            self.popitem(last=False)


_TABLE_BUILD_METHOD = "DuffyRadial"
_DUFFY_PROGRESS_STAGES = 3
_ARITHMETIC_INVARIANT_CACHE = _BoundedCache(128)
_ORBIT_CANONICAL_CACHE = _BoundedCache(64)
_ORBIT_STRUCTURE_CACHE = _BoundedCache(128)
_ORBIT_RECONSTRUCTION_MAPS_CACHE = _BoundedCache(128)
_ONLINE_SYMMETRY_MAPS_CACHE = _BoundedCache(128)
_FUSED_DUFFY_SCHEDULE_CACHE = _BoundedCache(64)
_DUFFY_KERNEL_LAMBDA_CACHE = _BoundedCache(128)
_DUFFY_NATIVE_C_CACHE = _BoundedCache(64)
_DUFFY_CHUNK_MAX_EVALS = 524_288

#: Environment variable that turns the batched-to-scalar DuffyRadial fallback
#: into a hard error.
DUFFY_NO_FALLBACK_ENV_VAR = "VOLUMENTIAL_DUFFY_NO_FALLBACK"

#: Recognized values of ``table.build_routing``.
DUFFY_BUILD_ROUTINGS = (
    "batched",
    "scalar",
    "scalar-adaptive",
    "scalar-fallback",
)

#: Revision of the DuffyRadial builders recorded on tables and cache payloads.
DUFFY_BUILDER_REVISION = 3

#: Default constant-density row-sum relative tolerance above which a Duffy
#: table build emits a :class:`UserWarning` in double precision.
DUFFY_ROW_SUM_WARN_TOL = 1e-10

EXTERNAL_TABLE_BUILD_METHOD = "ExternalAssembly"


def _duffy_fallback_is_disabled():
    """Whether :data:`DUFFY_NO_FALLBACK_ENV_VAR` forbids the scalar fallback."""
    val = os.environ.get(DUFFY_NO_FALLBACK_ENV_VAR)
    return val is not None and val.strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


# {{{ sumpy symbolic -> pymbolic


def _sumpy_symbolic_to_pymbolic(expr):
    """Convert *expr* from sumpy's active symbolic backend to :mod:`pymbolic`."""
    import sumpy.symbolic as sumpy_sym

    to_pymbolic = getattr(sumpy_sym, "to_pymbolic", None)
    return (
        to_pymbolic(expr)
        if to_pymbolic is not None
        else sumpy_sym.SympyToPymbolicMapper()(expr)
    )


def _symbolic_constant_as_number(expr):
    """*expr* as a Python number if it is symbol-free, otherwise *None*."""
    free = getattr(expr, "free_symbols", None)
    if free is None or free:
        return None
    try:
        value = complex(expr)
    except (ArithmeticError, AttributeError, RuntimeError, TypeError, ValueError):
        return None
    if not cmath.isfinite(value):
        return None
    return value.real if value.imag == 0.0 else value


def kernel_global_scaling_const_to_pymbolic(kernel):
    r"""*kernel*'s global scaling constant as a :mod:`pymbolic` expression.

    For every kernel Volumential tabulates the constant is a pure number --
    :math:`-1/(2\pi)`, :math:`1/(4\pi)`, :math:`i/4` -- so it is folded to a
    literal here.  Kernels whose scaling still carries a symbol go through the
    backend-aware mapper unchanged.
    """
    expr = kernel.get_global_scaling_const()
    value = _symbolic_constant_as_number(expr)
    if isinstance(value, complex):
        return np.complex128(value)
    return value if value is not None else _sumpy_symbolic_to_pymbolic(expr)


# }}}


# {{{ kernel symmetry & conversion helpers


def _kernel_symmetry_meta(kernel):
    """Return ``(constraint, sign_eval)`` for table-entry orbit folding."""
    if kernel is None:
        return (lambda s, p: True), (lambda s, p: 1)

    from volumential.kernels.free_space import _Component

    if isinstance(kernel, _Component):
        axes = kernel.tensor_axes
        return (
            lambda s, p, _ax=axes: all(p[i] == i for i in _ax),
            lambda s, p, _ax=axes: int(np.prod([s[i] for i in _ax])),
        )

    cls_name = kernel.__class__.__name__
    if cls_name in {"AxisTargetDerivative", "AxisSourceDerivative"} and hasattr(
        kernel, "inner_kernel"
    ):
        axis = int(kernel.axis)
        ic, isgn = _kernel_symmetry_meta(kernel.inner_kernel)
        return (
            lambda s, p: p[axis] == axis and ic(s, p),
            lambda s, p: int(s[axis]) * int(isgn(s, p)),
        )

    if cls_name == "DirectionalSourceDerivative":
        src_dir_raw = getattr(kernel, "_volumential_source_direction", None)
        dim = int(getattr(kernel.inner_kernel, "dim", 0) or 0)
        ic, isgn = _kernel_symmetry_meta(kernel.inner_kernel)
        if src_dir_raw is None:
            return (
                lambda s, p: (
                    (dim <= 0 or tuple(p) == tuple(range(dim)))
                    and all(int(v) == 1 for v in s)
                ),
                lambda s, p: 1,
            )
        src_dir = np.asarray(src_dir_raw, dtype=np.float64)
        if dim > 0 and src_dir.shape != (dim,):
            raise ValueError(
                f"symmetry_source_direction has incompatible shape "
                f"{src_dir.shape}; expected ({dim},)"
            )

        def _xform(s, p):
            return (src_dir * np.asarray(s, dtype=np.float64))[
                np.asarray(p, dtype=np.int32)
            ]

        def _constraint(s, p):
            v = _xform(s, p)
            return bool(
                (np.allclose(v, src_dir) or np.allclose(v, -src_dir)) and ic(s, p)
            )

        def _sign_eval(s, p):
            v = _xform(s, p)
            if np.allclose(v, src_dir):
                return int(isgn(s, p))
            if np.allclose(v, -src_dir):
                return int(-isgn(s, p))
            raise RuntimeError(
                "unexpected non-collinear directional symmetry transform"
            )

        return _constraint, _sign_eval

    if hasattr(kernel, "inner_kernel"):
        return _kernel_symmetry_meta(kernel.inner_kernel)

    if hasattr(kernel, "icomp") and hasattr(kernel, "jcomp"):
        axes = tuple(
            int(getattr(kernel, a))
            for a in ("icomp", "jcomp", "kcomp")
            if hasattr(kernel, a)
        )
        return (
            lambda s, p, _ax=axes: all(p[i] == i for i in _ax),
            lambda s, p, _ax=axes: int(np.prod([s[i] for i in _ax])),
        )

    return (lambda s, p: True), (lambda s, p: 1)


def _kernel_requires_identity_online_symmetry_maps(kernel):
    """Return whether online source-mode symmetry maps must be identity."""
    if kernel is None:
        return False
    dim = int(getattr(kernel, "dim", 0) or 0)
    if dim <= 0:
        return False
    constraint, sign_eval = _kernel_symmetry_meta(kernel)
    return any(
        not constraint(st, pt) or int(sign_eval(st, pt)) != 1
        for st in product((-1, 1), repeat=dim)
        for pt in permutations(range(dim))
    )


def _require_integrable_duffy_kernel(kernel):
    """Reject non-integrable/hypersingular self entries before Duffy build."""
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        DirectionalDerivative,
        HelmholtzKernel,
        LaplaceKernel,
        YukawaKernel,
    )

    from volumential.kernels.free_space import (
        RieszPotentialKernel,
        _FractionalOffDiagonalKernel,
    )

    wrappers = set()
    deriv_order = 0
    while hasattr(kernel, "inner_kernel"):
        wrappers.add(type(kernel).__name__)
        if isinstance(
            kernel,
            (AxisTargetDerivative, AxisSourceDerivative, DirectionalDerivative),
        ):
            deriv_order += 1
        kernel = kernel.inner_kernel
    if isinstance(kernel, _FractionalOffDiagonalKernel):
        raise ValueError(
            "the hypersingular fractional Laplacian self entry is not integrable "
            "via ordinary Duffy quadrature; use fractional_cell_constant_table "
            "or register an externally regularized table with "
            "register_external_table"
        )
    if (
        isinstance(kernel, RieszPotentialKernel)
        and 2.0 * float(kernel.s) - deriv_order <= 0.0
    ):
        raise ValueError(
            f"Riesz potential derivative of order {deriv_order} with s={kernel.s!r} "
            "has a non-integrable self singularity (2*s - deriv_order <= 0) "
            "and cannot be built via ordinary Duffy quadrature; register an "
            "externally regularized table with register_external_table"
        )
    if (
        isinstance(kernel, (LaplaceKernel, HelmholtzKernel, YukawaKernel))
        and wrappers & {"AxisSourceDerivative", "DirectionalSourceDerivative"}
        and wrappers & {"AxisTargetDerivative", "DirectionalTargetDerivative"}
    ):
        raise ValueError(
            "mixed source/target derivatives require a distributional finite-part "
            "self entry; register an externally regularized table with "
            "register_external_table"
        )


def _is_sumpy_kernel_like(sknl):
    return hasattr(sknl, "get_expression") and hasattr(
        sknl, "get_global_scaling_const"
    )


def _kernel_uses_target_minus_source_displacement(kernel):
    """Return whether kernel evaluation should use (target - source)."""
    return kernel is not None and _is_sumpy_kernel_like(kernel)


def default_duffy_quad_orders(
    dim: int, quad_order: int, *, radial_rule: str = "tanh-sinh-fast"
) -> tuple[int, int]:
    """Return order-adaptive ``(regular_quad_order, radial_quad_order)`` defaults.

    At higher Gauss--Legendre basis orders *quad_order*, outer nodes approach
    the box boundary at distance :math:`O(1 / q^2)`, creating narrow peaks in
    both the angular/simplex and radial Duffy integrands for self and
    face-adjacent targets.  Scaling the default quadrature orders with
    ``(dim, quad_order)`` keeps default Duffy tables accurate across orders
    without penalizing low-order builds.  For ``radial_rule="tanh-sinh"``,
    automatic radial orders stay within the supported :mod:`mpmath` level
    limit.
    """
    d = int(dim)
    q = max(1, int(quad_order))
    if d == 1:
        reg, rad = 2, (41 if q <= 4 else max(61, 10 * q + 1))
    elif d == 2:
        if q <= 1:
            reg, rad = 20, 61
        elif q == 2:
            reg, rad = 32, 101
        elif q == 3:
            reg, rad = 40, 121
        elif q == 4:
            reg, rad = 48, 161
        elif q == 5:
            reg, rad = 56, 181
        elif q <= 8:
            reg, rad = 60, 201
        else:
            reg, rad = 8 * q, 20 * q + 41
    elif d == 3:
        if q <= 1:
            reg, rad = 16, 61
        elif q == 2:
            reg, rad = 20, 81
        elif q == 3:
            reg, rad = 28, 121
        elif q == 4:
            reg, rad = 32, 141
        else:
            reg, rad = min(48, 24 + 2 * q), min(201, 101 + 10 * q)
    else:
        reg, rad = max(20, 8 * q), max(61, 20 * q + 41)

    if str(radial_rule) == "tanh-sinh":
        # mpmath tanh-sinh uses level = max(3, radial_quad_order // 5) with a
        # hard cap of level 16; order 61 already reaches level 12.
        rad = min(rad, 61)
    return (reg, rad)


@dataclass(frozen=True)
class DuffyBuildConfig:
    """Quadrature settings for one Duffy near-field table build.

    Carries a build's accuracy knobs from the caller to
    :meth:`NearFieldInteractionTable.build_table_via_duffy_radial`: radial
    rule and order, regular (angular/tensor) order, and mpmath working precision.
    Leaving *regular_quad_order* or *radial_quad_order* as ``None`` (or
    ``"auto"``) selects order-adaptive defaults for ``(dim, quad_order)`` via
    :func:`default_duffy_quad_orders`.
    """

    radial_rule: str = "tanh-sinh-fast"
    regular_quad_order: object = None
    radial_quad_order: object = None
    mp_dps: int = 50

    def resolve(self, dim: int, quad_order: int) -> DuffyBuildConfig:
        """Return a concrete config with integer orders for *(dim, quad_order)*."""
        def_reg, def_rad = default_duffy_quad_orders(
            int(dim), int(quad_order), radial_rule=str(self.radial_rule)
        )
        reg = (
            def_reg
            if _is_auto_quad_order(self.regular_quad_order)
            else int(self.regular_quad_order)  # type: ignore[arg-type]
        )
        rad = (
            def_rad
            if _is_auto_quad_order(self.radial_quad_order)
            else int(self.radial_quad_order)  # type: ignore[arg-type]
        )
        return DuffyBuildConfig(
            radial_rule=str(self.radial_rule),
            regular_quad_order=reg,
            radial_quad_order=rad,
            mp_dps=int(self.mp_dps),
        )

    def cache_key(
        self, dim: int | None = None, quad_order: int | None = None
    ) -> tuple[str, int | None, int | None, int]:
        """Return a hashable cache key encoding the Duffy quadrature rule.

        When both *dim* and *quad_order* are given, ``None`` / ``"auto"``
        orders are resolved to their concrete integer defaults first.
        """
        if dim is not None and quad_order is not None:
            resolved = self.resolve(dim, quad_order)
            return (
                str(resolved.radial_rule),
                int(resolved.regular_quad_order),  # type: ignore[arg-type]
                int(resolved.radial_quad_order),  # type: ignore[arg-type]
                int(resolved.mp_dps),
            )
        reg = (
            None
            if _is_auto_quad_order(self.regular_quad_order)
            else int(self.regular_quad_order)  # type: ignore[arg-type]
        )
        rad = (
            None
            if _is_auto_quad_order(self.radial_quad_order)
            else int(self.radial_quad_order)  # type: ignore[arg-type]
        )
        return (str(self.radial_rule), reg, rad, int(self.mp_dps))


@dataclass(frozen=True)
class SymmetryReductionDiagnostics:
    """What a table's symmetry reduction bought, and what it cost.

    Reported by
    :meth:`NearFieldInteractionTable.get_symmetry_reduction_diagnostics`:
    entry counts before/after reduction, orbit-size histogram, sign bookkeeping,
    payload sizes, and reconstruction error against *reference_data*.
    """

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


def _is_auto_quad_order(value):
    return value is None or (
        isinstance(value, str) and value.strip().lower() == "auto"
    )


def _real_points(points, dtype):
    """*points*, positions, as a real array of *dtype*."""
    pts = np.asarray(points)
    if np.iscomplexobj(pts):
        if np.any(pts.imag):
            raise ValueError("quadrature points must be real")
        pts = pts.real
    return np.asarray(pts, dtype=dtype)


def _sumpy_kernel_dim(sknl, fallback_dim=None):
    for attr in ("dim", "ambient_dim"):
        dim = getattr(sknl, attr, None)
        if isinstance(dim, (int, np.integer)):
            return int(dim)
    if fallback_dim is not None:
        return int(fallback_dim)
    raise TypeError(
        "Unable to determine sumpy kernel dimension; expected `dim` or "
        "`ambient_dim` attribute."
    )


def sumpy_kernel_to_lambda(sknl, fallback_dim=None, parameter_values=None):
    """Turn a :mod:`sumpy` kernel into a plain callable of its components.

    Lambdifies the kernel's symbolic expression (with source and target
    post-processing and global scaling constant), routing Hankel and modified
    Bessel calls to :mod:`scipy.special`.  *parameter_values* substitutes free
    symbols before lambdification; *fallback_dim* supplies the dimension when
    the kernel lacks ``dim`` and ``ambient_dim``.
    """
    if not _is_sumpy_kernel_like(sknl):
        raise TypeError(
            "sumpy_kernel_to_lambda requires a sumpy-like kernel object with "
            "get_expression and get_global_scaling_const methods"
        )
    import scipy.special as sp
    from sympy import Matrix, Symbol, lambdify, symbols

    dim = _sumpy_kernel_dim(sknl, fallback_dim=fallback_dim)
    args = [Symbol(f"x{i}") for i in range(dim)]
    arg_vec = Matrix(args)
    expr = (
        sknl.postprocess_at_target(
            sknl.postprocess_at_source(sknl.get_expression(args), arg_vec), arg_vec
        )
        * sknl.get_global_scaling_const()
    )
    if parameter_values:
        subs_map = {}
        for name, value in parameter_values.items():
            ns = str(name)
            subs_map[Symbol(ns)] = value
            subs_map[Symbol(f"_spatial_constant_{ns}")] = value
        expr = expr.subs(subs_map)

    def _h1(order, arg, nderivs=0):
        return sp.h1vp(order, arg, n=nderivs)

    def _bk(order, arg, nderivs=0):
        return sp.kvp(order, arg, n=nderivs)

    lmd = lambdify(
        symbols(" ".join(f"x{i}" for i in range(dim))),
        expr,
        modules=[
            {"hankel_1": _h1, "Hankel1": _h1, "besselk": _bk},
            "scipy",
            "numpy",
        ],
    )

    def func(x, y=None, z=None):
        return lmd(*(x, y, z)[:dim])

    return func


_KERNEL_REPR_CACHE: _BoundedCache = _BoundedCache(128)


def _kernel_repr_cached(knl) -> str:
    """Return ``repr(knl)``, caching expensive symbolic kernel stringification."""
    if knl is None:
        return "None"
    try:
        key = (type(knl), knl)
        cached = _KERNEL_REPR_CACHE.get(key)
        if cached is not None:
            return cached
        val = repr(knl)
        _KERNEL_REPR_CACHE[key] = val
        return val
    except TypeError:
        return repr(knl)


def _orbit_cache_key_vecs(case_vecs) -> tuple[tuple[int, ...], ...]:
    """Convert ``interaction_case_vecs`` to a hashable nested integer tuple."""
    return tuple(tuple(int(c) for c in vec) for vec in case_vecs)
