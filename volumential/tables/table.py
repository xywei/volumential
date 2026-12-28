# SPDX-License-Identifier: MIT
"""Near-field interaction table construction and hyperoctahedral orbit symmetry."""

from __future__ import annotations

import cmath
import hashlib
import logging
import numbers
import os
import time
import warnings
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace as dataclass_replace
from itertools import permutations, product

import numpy as np
import pyopencl as cl
from loopty import (
    Arr as _LooptyArr,
    Const as _LooptyConst,
    DType as _LooptyDType,
    Fin as _LooptyFin,
    Ragged as _LooptyRagged,
    dims as _loopty_dims,
    kernel as _loopty_kernel,
    let as _loopty_let,
    reduce_sum as _loopty_reduce_sum,
    scratch as _loopty_scratch,
)
from loopty.math import abs as _loopty_abs, where as _loopty_where
from pytools import memoize_method

import volumential.tables.duffy as squad
import volumential.tables.orbits as gallery
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d,
)
from volumential.tables.orbits import (
    ORBIT_BLOCK_WINDOW_ENTRIES,
    CovariantDerivativeOrbitSpec,
    OrbitStructure,
    _build_fast_scalar_arithmetic_orbit_reconstruction,
    _build_scalar_arithmetic_orbit_reconstruction,
    b_code_apply_node_index,
    build_arithmetic_case_metadata,
    build_orbit_structure,
    canonicalize_entries,
    enumerate_orbit_representatives,
    enumerate_scalar_arithmetic_representatives,
    reconstruct_derivative_case,
    reduced_entry_map,
    unfold_reduced_entries,
)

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
DUFFY_BUILDER_REVISION = 2

EXTERNAL_TABLE_BUILD_METHOD = "ExternalAssembly"


def _duffy_fallback_is_disabled():
    """Whether :data:`DUFFY_NO_FALLBACK_ENV_VAR` forbids the scalar fallback."""
    val = os.environ.get(DUFFY_NO_FALLBACK_ENV_VAR)
    return val is not None and val.strip().lower() not in ("", "0", "false", "no", "off")


# {{{ sumpy symbolic -> pymbolic


def _sumpy_symbolic_to_pymbolic(expr):
    """Convert *expr* from sumpy's active symbolic backend to :mod:`pymbolic`."""
    import sumpy.symbolic as sumpy_sym

    to_pymbolic = getattr(sumpy_sym, "to_pymbolic", None)
    return to_pymbolic(expr) if to_pymbolic is not None else sumpy_sym.SympyToPymbolicMapper()(expr)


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
                lambda s, p: (dim <= 0 or tuple(p) == tuple(range(dim)))
                and all(int(v) == 1 for v in s),
                lambda s, p: 1,
            )
        src_dir = np.asarray(src_dir_raw, dtype=np.float64)
        if dim > 0 and src_dir.shape != (dim,):
            raise ValueError(
                f"symmetry_source_direction has incompatible shape {src_dir.shape}; expected ({dim},)"
            )

        def _xform(s, p):
            return (src_dir * np.asarray(s, dtype=np.float64))[np.asarray(p, dtype=np.int32)]

        def _constraint(s, p):
            v = _xform(s, p)
            return bool((np.allclose(v, src_dir) or np.allclose(v, -src_dir)) and ic(s, p))

        def _sign_eval(s, p):
            v = _xform(s, p)
            if np.allclose(v, src_dir):
                return int(isgn(s, p))
            if np.allclose(v, -src_dir):
                return int(-isgn(s, p))
            raise RuntimeError("unexpected non-collinear directional symmetry transform")

        return _constraint, _sign_eval

    if hasattr(kernel, "inner_kernel"):
        return _kernel_symmetry_meta(kernel.inner_kernel)

    if hasattr(kernel, "icomp") and hasattr(kernel, "jcomp"):
        axes = tuple(
            int(getattr(kernel, a)) for a in ("icomp", "jcomp", "kcomp") if hasattr(kernel, a)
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
    """Reject non-integrable/hypersingular self entries before ordinary Duffy quadrature."""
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
            "or register an externally regularized table with register_external_table"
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
            "self entry; register an externally regularized table with register_external_table"
        )


def _is_sumpy_kernel_like(sknl):
    return hasattr(sknl, "get_expression") and hasattr(sknl, "get_global_scaling_const")


def _kernel_uses_target_minus_source_displacement(kernel):
    """Return whether kernel evaluation should use (target - source)."""
    return kernel is not None and _is_sumpy_kernel_like(kernel)


@dataclass(frozen=True)
class DuffyBuildConfig:
    """Quadrature settings for one Duffy near-field table build.

    Carries a build's accuracy knobs from the caller to
    :meth:`NearFieldInteractionTable.build_table_via_duffy_radial`: radial
    rule and order, regular (angular/tensor) order, and mpmath working precision.
    """

    radial_rule: str = "tanh-sinh-fast"
    regular_quad_order: object = 20
    radial_quad_order: object = 61
    mp_dps: int = 50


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
    return value is None or (isinstance(value, str) and value.strip().lower() == "auto")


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
        "Unable to determine sumpy kernel dimension; expected `dim` or `ambient_dim` attribute."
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

    h1 = lambda order, arg, nderivs=0: sp.h1vp(order, arg, n=nderivs)
    bk = lambda order, arg, nderivs=0: sp.kvp(order, arg, n=nderivs)
    lmd = lambdify(
        symbols(" ".join(f"x{i}" for i in range(dim))),
        expr,
        modules=[{"hankel_1": h1, "Hankel1": h1, "besselk": bk}, "scipy", "numpy"],
    )

    def func(x, y=None, z=None):
        return lmd(*(x, y, z)[:dim])

    return func


# {{{ Idiomatic Loopty Duffy quadrature accumulation @kernels

_n_tgt_df, _n_orth_df, _n_node_df = _loopty_dims("n_tgt_df n_orth_df n_node_df")
_r_duffy_orth = _LooptyRagged("duffy_orth")
_r_duffy_mode = _LooptyRagged("duffy_mode")
_T_duffy_geom = _LooptyDType("T_duffy_geom")
_T_duffy_acc = _LooptyDType("T_duffy_acc")


@_loopty_kernel
def duffy_quad_accum_const_kernel(
    orth_ids: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_orth, _LooptyFin[_n_orth_df]],  # pyright: ignore[reportInvalidTypeForm]
    kw: _LooptyArr[_LooptyFin[_n_orth_df], _LooptyFin[_n_node_df], _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    result: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Accumulate weighted Duffy quadrature values for ``quad_order == 1``."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        for io in orth_ids.dom[itgt]:
            iorth = _loopty_let(orth_ids[itgt, io])
            for inode in kw.dom[0]:
                w = _loopty_let(kw[iorth, inode])
                for im in result.dom[itgt]:
                    result[itgt, im] += w


@_loopty_kernel
def duffy_quad_accum_1d_kernel(
    decomp_0: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_ids: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_orth, _LooptyFin[_n_orth_df]],  # pyright: ignore[reportInvalidTypeForm]
    orth_s0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u0: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    kw: _LooptyArr[_LooptyFin[_n_orth_df], _LooptyFin[_n_node_df], _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    interp_nodes: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    bary_w: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    interp_tol: _T_duffy_geom,  # pyright: ignore[reportInvalidTypeForm]
    mode_i0: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    result: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    *,
    q_ord: _LooptyConst[int] = 4,  # pyright: ignore[reportInvalidTypeForm]
):
    """Accumulate 1D Duffy barycentric Lagrange integrals per target."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        b0 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        d0_t = _loopty_let(decomp_0[itgt])
        for io in orth_ids.dom[itgt]:
            iorth = _loopty_let(orth_ids[itgt, io])
            s0 = _loopty_let(orth_s0[iorth])
            l0 = _loopty_let(orth_l0[iorth])
            for inode in cone_u0.dom:
                w = _loopty_let(kw[iorth, inode])
                q0 = _loopty_let(d0_t + s0 * l0 * cone_u0[inode])
                hit0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol, 1.0, 0.0
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q0 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                for jq in interp_nodes.dom:
                    df0 = _loopty_let(q0 - interp_nodes[jq])
                    n0 = _loopty_let(_loopty_abs(df0) < interp_tol)
                    b0[jq] = _loopty_where(
                        hit0 > 0.0,
                        _loopty_where(n0, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n0, 1.0, df0))
                        / _loopty_where(hit0 > 0.0, 1.0, den0),
                    )
                for im in result.dom[itgt]:
                    m0 = _loopty_let(mode_i0[itgt, im])
                    result[itgt, im] += w * b0[m0]


@_loopty_kernel
def duffy_quad_accum_2d_kernel(
    decomp_0: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    decomp_1: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_ids: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_orth, _LooptyFin[_n_orth_df]],  # pyright: ignore[reportInvalidTypeForm]
    orth_s0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_s1: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l1: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u0: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u1: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    kw: _LooptyArr[_LooptyFin[_n_orth_df], _LooptyFin[_n_node_df], _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    interp_nodes: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    bary_w: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    interp_tol: _T_duffy_geom,  # pyright: ignore[reportInvalidTypeForm]
    mode_i0: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    mode_i1: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    result: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    *,
    q_ord: _LooptyConst[int] = 4,  # pyright: ignore[reportInvalidTypeForm]
):
    """Accumulate 2D Duffy barycentric Lagrange integrals per target."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        b0 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        b1 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        d0_t = _loopty_let(decomp_0[itgt])
        d1_t = _loopty_let(decomp_1[itgt])
        for io in orth_ids.dom[itgt]:
            iorth = _loopty_let(orth_ids[itgt, io])
            s0 = _loopty_let(orth_s0[iorth])
            s1 = _loopty_let(orth_s1[iorth])
            l0 = _loopty_let(orth_l0[iorth])
            l1 = _loopty_let(orth_l1[iorth])
            for inode in cone_u0.dom:
                w = _loopty_let(kw[iorth, inode])
                q0 = _loopty_let(d0_t + s0 * l0 * cone_u0[inode])
                q1 = _loopty_let(d1_t + s1 * l1 * cone_u1[inode])
                hit0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol, 1.0, 0.0
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q0 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                hit1 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol, 1.0, 0.0
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den1 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q1 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                for jq in interp_nodes.dom:
                    df0 = _loopty_let(q0 - interp_nodes[jq])
                    n0 = _loopty_let(_loopty_abs(df0) < interp_tol)
                    b0[jq] = _loopty_where(
                        hit0 > 0.0,
                        _loopty_where(n0, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n0, 1.0, df0))
                        / _loopty_where(hit0 > 0.0, 1.0, den0),
                    )
                    df1 = _loopty_let(q1 - interp_nodes[jq])
                    n1 = _loopty_let(_loopty_abs(df1) < interp_tol)
                    b1[jq] = _loopty_where(
                        hit1 > 0.0,
                        _loopty_where(n1, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n1, 1.0, df1))
                        / _loopty_where(hit1 > 0.0, 1.0, den1),
                    )
                for im in result.dom[itgt]:
                    m0 = _loopty_let(mode_i0[itgt, im])
                    m1 = _loopty_let(mode_i1[itgt, im])
                    result[itgt, im] += w * (b0[m0] * b1[m1])


@_loopty_kernel
def duffy_quad_accum_3d_kernel(
    decomp_0: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    decomp_1: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    decomp_2: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_ids: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_orth, _LooptyFin[_n_orth_df]],  # pyright: ignore[reportInvalidTypeForm]
    orth_s0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_s1: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_s2: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l1: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l2: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u0: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u1: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u2: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    kw: _LooptyArr[_LooptyFin[_n_orth_df], _LooptyFin[_n_node_df], _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    interp_nodes: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    bary_w: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    interp_tol: _T_duffy_geom,  # pyright: ignore[reportInvalidTypeForm]
    mode_i0: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    mode_i1: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    mode_i2: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    result: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    *,
    q_ord: _LooptyConst[int] = 4,  # pyright: ignore[reportInvalidTypeForm]
):
    """Accumulate 3D Duffy barycentric Lagrange integrals per target."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        b0 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        b1 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        b2 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        d0_t = _loopty_let(decomp_0[itgt])
        d1_t = _loopty_let(decomp_1[itgt])
        d2_t = _loopty_let(decomp_2[itgt])
        for io in orth_ids.dom[itgt]:
            iorth = _loopty_let(orth_ids[itgt, io])
            s0 = _loopty_let(orth_s0[iorth])
            s1 = _loopty_let(orth_s1[iorth])
            s2 = _loopty_let(orth_s2[iorth])
            l0 = _loopty_let(orth_l0[iorth])
            l1 = _loopty_let(orth_l1[iorth])
            l2 = _loopty_let(orth_l2[iorth])
            for inode in cone_u0.dom:
                w = _loopty_let(kw[iorth, inode])
                q0 = _loopty_let(d0_t + s0 * l0 * cone_u0[inode])
                q1 = _loopty_let(d1_t + s1 * l1 * cone_u1[inode])
                q2 = _loopty_let(d2_t + s2 * l2 * cone_u2[inode])
                hit0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol, 1.0, 0.0
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q0 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                hit1 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol, 1.0, 0.0
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den1 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q1 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                hit2 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q2 - interp_nodes[jq_r]) < interp_tol, 1.0, 0.0
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den2 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q2 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q2 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q2 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                for jq in interp_nodes.dom:
                    df0 = _loopty_let(q0 - interp_nodes[jq])
                    n0 = _loopty_let(_loopty_abs(df0) < interp_tol)
                    b0[jq] = _loopty_where(
                        hit0 > 0.0,
                        _loopty_where(n0, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n0, 1.0, df0))
                        / _loopty_where(hit0 > 0.0, 1.0, den0),
                    )
                    df1 = _loopty_let(q1 - interp_nodes[jq])
                    n1 = _loopty_let(_loopty_abs(df1) < interp_tol)
                    b1[jq] = _loopty_where(
                        hit1 > 0.0,
                        _loopty_where(n1, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n1, 1.0, df1))
                        / _loopty_where(hit1 > 0.0, 1.0, den1),
                    )
                    df2 = _loopty_let(q2 - interp_nodes[jq])
                    n2 = _loopty_let(_loopty_abs(df2) < interp_tol)
                    b2[jq] = _loopty_where(
                        hit2 > 0.0,
                        _loopty_where(n2, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n2, 1.0, df2))
                        / _loopty_where(hit2 > 0.0, 1.0, den2),
                    )
                for im in result.dom[itgt]:
                    m0 = _loopty_let(mode_i0[itgt, im])
                    m1 = _loopty_let(mode_i1[itgt, im])
                    m2 = _loopty_let(mode_i2[itgt, im])
                    result[itgt, im] += w * (b0[m0] * b1[m1] * b2[m2])


_DUFFY_LOOPTY_KERNELS = {
    "const": duffy_quad_accum_const_kernel,
    1: duffy_quad_accum_1d_kernel,
    2: duffy_quad_accum_2d_kernel,
    3: duffy_quad_accum_3d_kernel,
}


def duffy_quad_accum_schedule(
    dim: int,
    quad_order: int,
    geom_dtype_str: str = "<f8",
    acc_dtype_str: str = "<f8",
    *,
    target: str = "c",
):
    """Build a checked multi-target Loopty :class:`~loopty.Schedule` for Duffy accumulation."""
    from loopty import Schedule

    key = (int(dim), int(quad_order), str(geom_dtype_str), str(acc_dtype_str), str(target))
    cached = _FUSED_DUFFY_SCHEDULE_CACHE.get(key)
    if cached is not None:
        return cached
    g_dt = np.dtype(geom_dtype_str)
    a_dt = np.dtype(acc_dtype_str)
    if int(quad_order) == 1:
        kern = _DUFFY_LOOPTY_KERNELS["const"].specialize(T_duffy_acc=a_dt)
    else:
        kern = _DUFFY_LOOPTY_KERNELS[int(dim)].specialize(
            T_duffy_geom=g_dt, T_duffy_acc=a_dt, q_ord=int(quad_order)
        )
    sched = Schedule(kern, target=target)
    if a_dt.kind == "c":
        sched = sched.split_complex()
    if target == "c":
        sched = sched.parallel(sched.loop("itgt")).with_host_isa()
    elif target == "opencl":
        sched = sched.on_groups(sched.loop("itgt"), axis=0)
    _FUSED_DUFFY_SCHEDULE_CACHE[key] = sched
    return sched


def _compile_duffy_quad_accum_native_c(
    dim: int,
    quad_order: int,
    geom_dtype_str: str,
    acc_dtype_str: str,
):
    """Compile and cache the Native-C Duffy quadrature accumulation kernel."""
    from volumential._runtime.native_c_backend import compile_native_c_schedule

    key = (int(dim), int(quad_order), str(geom_dtype_str), str(acc_dtype_str))
    cached = _DUFFY_NATIVE_C_CACHE.get(key)
    if cached is not None:
        return cached
    sched = duffy_quad_accum_schedule(
        dim, quad_order, geom_dtype_str, acc_dtype_str, target="c"
    )
    compiled = compile_native_c_schedule(sched)
    _DUFFY_NATIVE_C_CACHE[key] = compiled
    return compiled


def _get_duffy_kernel_evaluator(integral_knl, dim: int, kernel_kwargs):
    """Return a cached vectorized callable evaluating *integral_knl* on displacements."""
    kw_items = tuple(sorted((str(k), v) for k, v in (kernel_kwargs or {}).items()))
    key = (_kernel_repr_cached(integral_knl), int(dim), kw_items)
    cached = _DUFFY_KERNEL_LAMBDA_CACHE.get(key)
    if cached is not None:
        return cached
    fn = sumpy_kernel_to_lambda(
        integral_knl, fallback_dim=dim, parameter_values=dict(kw_items) if kw_items else None
    )
    _DUFFY_KERNEL_LAMBDA_CACHE[key] = fn
    return fn


# }}}


# }}}


# {{{ NearFieldInteractionTable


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


class NearFieldInteractionTable:
    """Class for a near-field interaction table.

    Stores precomputed singular integrals on template boxes ``[0, extent]^dim``
    and supports hyperoctahedral orbit symmetry reduction and rescaling.
    """

    def __init__(
        self,
        quad_order,
        method="gauss-legendre",
        dim=2,
        kernel_func=None,
        kernel_type=None,
        sumpy_kernel=None,
        build_method=_TABLE_BUILD_METHOD,
        source_box_extent=1,
        dtype=np.float64,
        derive_kernel_func=True,
        progress_bar=True,
        **kwargs,
    ):
        self.quad_order = quad_order
        self.dim = dim
        self.dtype = np.dtype(dtype).type
        assert source_box_extent > 0
        self.source_box_extent = source_box_extent
        self.center = np.full(self.dim, 0.5 * self.source_box_extent)

        if build_method is None:
            build_method = _TABLE_BUILD_METHOD
        if build_method != _TABLE_BUILD_METHOD:
            raise NotImplementedError(
                f"Unsupported build_method={build_method!r}; use {_TABLE_BUILD_METHOD}."
            )
        self.build_method = _TABLE_BUILD_METHOD
        self._auto_build_queue = None
        self._orbit_info_cache = {}

        sym_dir = kwargs.pop("symmetry_source_direction", None)
        self.symmetry_source_direction = (
            None if sym_dir is None else np.asarray(sym_dir, dtype=np.float64)
        )

        if kernel_func is None and sumpy_kernel is not None and derive_kernel_func:
            if not _is_sumpy_kernel_like(sumpy_kernel):
                raise TypeError(
                    "Unsupported sumpy_kernel object. Provide a sumpy-like kernel "
                    "with get_expression/get_global_scaling_const, pass kernel_func "
                    "explicitly, or set derive_kernel_func=False."
                )
            kernel_func = sumpy_kernel_to_lambda(sumpy_kernel, fallback_dim=dim)

        if dim not in (1, 2, 3):
            raise NotImplementedError
        self.kernel_func = kernel_func
        self.kernel_type = kernel_type
        self.integral_knl = sumpy_kernel

        self.n_q_points = self.quad_order**dim
        self.mode_normalizers = np.zeros(self.n_q_points, dtype=self.dtype)
        self.kernel_exterior_normalizers = np.zeros(self.n_q_points, dtype=self.dtype)
        self.n_pairs = self.n_q_points**2

        precomputed_gallery = kwargs.pop("_precomputed_gallery", None)
        if precomputed_gallery is not None:
            self.interaction_case_vecs, self.case_encode, self.case_indices = precomputed_gallery
        else:
            self.interaction_case_vecs, self.case_encode, self.case_indices = (
                gallery.generate_list1_gallery(self.dim)
            )
        self.n_cases = len(self.interaction_case_vecs)

        precomputed_q_points = kwargs.pop("precomputed_q_points", None)
        if precomputed_q_points is not None:
            q_points = _real_points(precomputed_q_points, self._get_geom_dtype())
            expected_shape = (self.n_q_points, self.dim)
            if q_points.shape != expected_shape:
                raise ValueError(
                    f"precomputed_q_points has shape {q_points.shape}, expected {expected_shape}"
                )
            self.q_points = q_points
        elif method == "gauss-legendre":
            nodes_1d, _ = np.polynomial.legendre.leggauss(self.quad_order)
            pts_1d = 0.5 * self.source_box_extent * (nodes_1d + 1.0)
            grids = np.meshgrid(*([pts_1d] * self.dim), indexing="ij")
            self.q_points = np.stack([g.ravel() for g in grids], axis=-1).astype(
                self._get_geom_dtype(), copy=False
            )
        else:
            raise NotImplementedError

        self.reduced_entry_ids = None
        self._data = None
        if progress_bar:
            from pytools import ProgressBar

            total_evals = (
                self.n_q_points + _DUFFY_PROGRESS_STAGES if self.dim == 2 else _DUFFY_PROGRESS_STAGES
            )
            self.pb = ProgressBar("Building table:", total_evals)
        else:
            self.pb = None

        self.is_built = False
        self.last_duffy_order_selection = None
        self.last_duffy_build_timings = None
        self.table_data_is_symmetry_reduced = False
        self.build_routing = None
        self.build_fallback_reason = None
        self.builder_revision = None

    @property
    def data(self):
        """The table entries, allocated full of NaN on first access."""
        if self._data is None:
            self._data = np.full(self._full_entry_count(), np.nan, dtype=self.dtype)
        return self._data

    @data.setter
    def data(self, value):
        """Replace table entries with a dense array, disabling reduced storage."""
        self._data = np.asarray(value, dtype=self.dtype)
        self.reduced_entry_ids = None
        self.table_data_is_symmetry_reduced = False

    def _get_geom_dtype(self):
        dt = np.dtype(self.dtype)
        return np.float64 if np.issubdtype(dt, np.complexfloating) else dt.type

    def _get_batched_accumulation_dtype(self):
        dt = np.dtype(self.dtype)
        if np.issubdtype(dt, np.complexfloating):
            return dt.type
        if self.integral_knl is not None and bool(
            getattr(self.integral_knl, "is_complex_valued", False)
        ):
            return np.complex128
        return dt.type

    # {{{ indexing & modes

    def get_entry_index(self, source_mode_index, target_point_index, case_id):
        """Full table entry id of one (source mode, target, case) interaction.

        On a symmetry-reduced table this resolves to the entry's orbit
        representative id.
        """
        assert 0 <= source_mode_index < self.n_q_points
        assert 0 <= target_point_index < self.n_q_points
        full_id = int(case_id * self.n_pairs + source_mode_index * self.n_q_points + target_point_index)
        if not self.table_data_is_symmetry_reduced:
            return full_id
        structure = self._get_orbit_structure()
        if structure is not None:
            rep, _ = canonicalize_entries(structure, np.array([full_id], dtype=np.int64))
            return int(rep[0])
        return int(self._get_orbit_canonical_info()["canonical_entry_ids"][full_id])

    def decode_index(self, entry_id):
        """Inverse of :meth:`get_entry_index` for unreduced full-table ids."""
        case_id, pair_id = divmod(entry_id, self.n_pairs)
        source_mode_index, target_point_index = divmod(pair_id, self.n_q_points)
        return {
            "case_index": case_id,
            "source_mode_index": source_mode_index,
            "target_point_index": target_point_index,
        }

    def unwrap_mode_index(self, mode_index):
        """Split a flat row-major basis-mode index into one index per axis."""
        return self._get_all_mode_axes()[int(mode_index)].tolist()

    def _build_mode_callable(self, mode_index, *, template):
        assert 0 <= mode_index < self.n_q_points
        idx, dim, dtype = self.unwrap_mode_index(mode_index), self.dim, self.dtype
        if self.quad_order == 1:
            def _const_mode(*coords):
                assert len(coords) == dim
                bc = np.broadcast_arrays(*(np.asarray(c) for c in coords))
                fv = np.ones(bc[0].shape, dtype=dtype)
                return fv.item() if all(c.ndim == 0 for c in bc) and fv.size == 1 else fv

            return _const_mode

        xi = np.array([p[dim - 1] for p in self.q_points[: self.quad_order]])
        if template:
            xi = xi / self.source_box_extent
        bary_w = barycentric_lagrange_weights(xi)
        extent = self.source_box_extent

        def _remap(c):
            arr = np.asarray(c)
            return arr if template else np.where((arr < 0) | (arr > extent), 0.5 * (arr + extent), arr)

        def _mode(*coords):
            assert len(coords) == dim
            is_scalar = all(np.asarray(c).ndim == 0 for c in coords)
            fv = np.ones(_remap(coords[0]).shape, dtype=dtype)
            for d, coord in enumerate(coords):
                fv = np.multiply(fv, evaluate_lagrange_basis_1d(xi, idx[d], _remap(coord), weights=bary_w))
            return fv.item() if is_scalar and fv.size == 1 else fv

        return _mode

    def get_template_mode(self, mode_index):
        """Return the *mode_index*-th basis mode of the template box as a callable."""
        return self._build_mode_callable(mode_index, template=True)

    def get_mode(self, mode_index):
        """Return the *mode_index*-th basis mode defined on the source box."""
        return self._build_mode_callable(mode_index, template=False)

    def find_target_point(self, target_point_index, case_index):
        """Return the target point coordinates in the source-box frame."""
        assert 0 <= target_point_index < self.n_q_points
        return self._get_case_target_points()[:, int(case_index), int(target_point_index)].copy()

    # }}}

    # {{{ reduced & full storage accessors

    def _full_entry_count(self):
        return int(self.n_cases * self.n_pairs)

    def _uses_dense_entry_indexing(self):
        return self._data is not None and int(len(self._data)) == self._full_entry_count()

    def get_entry_data(self, entry_id):
        """Return the requested entry value from full or orbit-reduced storage."""
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                raise RuntimeError("table data has not been built")
            return self._data[entry_id]
        structure = self._get_orbit_structure()
        if structure is not None:
            rep, sign = canonicalize_entries(structure, np.array([int(entry_id)], dtype=np.int64))
            return self.dtype(sign[0]) * self.get_entry_data_for_full_indices([int(rep[0])])[0]
        info = self._get_orbit_canonical_info()
        cid = int(info["canonical_entry_ids"][entry_id])
        return self.dtype(info["canonical_scales"][entry_id]) * self.get_entry_data_for_full_indices([cid])[0]

    def get_reduced_entry_ids(self):
        """Return full entry IDs stored by the current reduced representation."""
        if not self.table_data_is_symmetry_reduced:
            return np.empty(0, dtype=np.int64) if self._data is None else np.arange(len(self._data), dtype=np.int64)
        if self.reduced_entry_ids is not None:
            return np.asarray(self.reduced_entry_ids, dtype=np.int64)
        if self._uses_dense_entry_indexing():
            return np.flatnonzero(np.isfinite(self._data)).astype(np.int64)
        raise RuntimeError("compact reduced table is missing reduced_entry_ids")

    def get_reduced_table_data(self):
        """Return ``(full_entry_ids, values)`` for stored table entries."""
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=self.dtype)
            data = np.asarray(self._data)
            return np.arange(len(data), dtype=np.int64), data
        entry_ids = self.get_reduced_entry_ids()
        data = np.asarray(self._data)
        return (entry_ids, data[entry_ids] if self._uses_dense_entry_indexing() else data)

    def set_reduced_table_data(self, entry_ids, values):
        """Store reduced table values compactly by full entry ID."""
        entry_ids = np.asarray(entry_ids, dtype=np.int64)
        values = np.asarray(values, dtype=self.dtype)
        if entry_ids.ndim != 1 or values.ndim != 1:
            raise ValueError("entry_ids and values must be one-dimensional")
        if entry_ids.shape != values.shape:
            raise ValueError("entry_ids and values must have the same shape for reduced storage")
        if entry_ids.size and not np.all(entry_ids[:-1] <= entry_ids[1:]):
            order = np.argsort(entry_ids, kind="stable")
            entry_ids, values = entry_ids[order], values[order]
        if entry_ids.size:
            if entry_ids[0] < 0 or entry_ids[-1] >= self._full_entry_count():
                raise ValueError("entry_ids must be valid full table entry IDs")
            if np.any(entry_ids[:-1] == entry_ids[1:]):
                raise ValueError("entry_ids must be unique")
        self.reduced_entry_ids = np.ascontiguousarray(entry_ids, dtype=np.int64)
        self._data = np.ascontiguousarray(values, dtype=self.dtype)
        self.table_data_is_symmetry_reduced = True

    def get_entry_data_for_full_indices(self, entry_ids):
        """Return stored values addressed by full table entry IDs."""
        entry_ids = np.asarray(entry_ids, dtype=np.int64)
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                raise RuntimeError("table data has not been built")
            return np.asarray(self._data)[entry_ids]
        if self._uses_dense_entry_indexing():
            vals = np.asarray(self._data)[entry_ids]
            if not np.all(np.isfinite(vals)):
                raise RuntimeError("missing canonical table entry data for orbit-reduced table")
            return vals
        stored = self.get_reduced_entry_ids()
        pos = np.searchsorted(stored, entry_ids)
        if np.any(pos >= len(stored)) or not np.array_equal(stored[pos], entry_ids):
            raise RuntimeError("missing canonical table entry data for compact orbit-reduced table")
        return np.asarray(self._data)[pos]

    def has_entry_data_for_full_indices(self, entry_ids):
        """Return whether all full entry IDs have stored finite values."""
        entry_ids = np.asarray(entry_ids, dtype=np.int64)
        if not self.table_data_is_symmetry_reduced:
            return self._data is not None and bool(np.all(np.isfinite(np.asarray(self._data)[entry_ids])))
        try:
            vals = self.get_entry_data_for_full_indices(entry_ids)
        except RuntimeError:
            return False
        return bool(np.all(np.isfinite(vals)))

    # }}}

    # {{{ orbit & symmetry caches

    def _get_barycentric_data(self):
        dt = self._get_geom_dtype()
        xi = np.asarray([p[self.dim - 1] for p in self.q_points[: self.quad_order]], dtype=dt)
        return xi, barycentric_lagrange_weights(xi).astype(dt)

    def _orbit_cache_key(self, direction_key=None):
        dkey = (
            direction_key
            if direction_key is not None
            else (
                None
                if self.symmetry_source_direction is None
                else tuple(np.asarray(self.symmetry_source_direction, dtype=float).tolist())
            )
        )
        return (
            int(self.dim),
            int(self.quad_order),
            _orbit_cache_key_vecs(self.interaction_case_vecs),
            _kernel_repr_cached(self.integral_knl),
            dkey,
        )

    def _cached_orbit(self, store, key, factory):
        if key in self._orbit_info_cache:
            return self._orbit_info_cache[key]
        if key in store:
            val = store[key]
            store.move_to_end(key)
        else:
            val = factory()
            store[key] = val
        self._orbit_info_cache[key] = val
        return val

    def _entry_index_arrays(self, entry_ids):
        n_q, n_pairs = np.int64(self.n_q_points), np.int64(self.n_pairs)
        smodes = ((entry_ids % n_pairs) // n_q).astype(np.int32)
        return {
            "case_indices": (entry_ids // n_pairs).astype(np.int32),
            "target_point_indices": (entry_ids % n_q).astype(np.int32),
            "source_mode_indices": smodes,
            "mode_axes": np.ascontiguousarray(self._get_all_mode_axes()[smodes], dtype=np.int32),
        }

    def _get_scalar_arithmetic_entry_ids(self):
        if self.dim not in (2, 3) or _kernel_requires_identity_online_symmetry_maps(self.integral_knl):
            return None
        key = ("scalar-arithmetic-ids", self._orbit_cache_key())
        if key in self._orbit_info_cache:
            return self._orbit_info_cache[key]
        cached = _ARITHMETIC_INVARIANT_CACHE.get(key)
        if cached is not None:
            self._orbit_info_cache[key] = cached
            return cached
        metadata = build_arithmetic_case_metadata(self)
        if metadata is None:
            return None
        entry_ids = np.ascontiguousarray(
            enumerate_scalar_arithmetic_representatives(self, metadata), dtype=np.int64
        )
        res = (entry_ids, metadata)
        _ARITHMETIC_INVARIANT_CACHE[key] = res
        self._orbit_info_cache[key] = res
        return res

    def _get_scalar_arithmetic_invariant_entry_info(self):
        key = ("scalar-arithmetic", self._orbit_cache_key())
        if key in self._orbit_info_cache:
            return self._orbit_info_cache[key]
        cached = _ARITHMETIC_INVARIANT_CACHE.get(key)
        if cached is not None:
            self._orbit_info_cache[key] = cached
            return cached
        scalar = self._get_scalar_arithmetic_entry_ids()
        if scalar is None:
            return None
        entry_ids, meta = scalar
        res = {
            "kind": "scalar-arithmetic-orbit",
            "entry_ids": entry_ids,
            **self._entry_index_arrays(entry_ids),
            "arithmetic_metadata": {k: v for k, v in meta.items() if k != "case_value_offsets_i64"},
        }
        _ARITHMETIC_INVARIANT_CACHE[key] = res
        self._orbit_info_cache[key] = res
        return res

    def _get_orbit_structure(self) -> OrbitStructure | None:
        return self._cached_orbit(
            _ORBIT_STRUCTURE_CACHE,
            ("orbit-structure", self._orbit_cache_key()),
            lambda: build_orbit_structure(self),
        )

    def _get_signed_arithmetic_entry_ids(self):
        structure = self._get_orbit_structure()
        if structure is None:
            return None
        # keyed by the symmetry group: kernels that share it share the array
        group = (
            int(self.dim), int(self.quad_order),
            _orbit_cache_key_vecs(self.interaction_case_vecs), structure.engine,
            structure.transform_signs.tobytes(), structure.transform_perms.tobytes(),
            structure.transform_characters.tobytes(),
        )
        return self._cached_orbit(
            _ARITHMETIC_INVARIANT_CACHE,
            ("signed-arithmetic-ids", group),
            lambda: np.ascontiguousarray(enumerate_orbit_representatives(structure), dtype=np.int64),
        )

    def _get_invariant_entry_ids(self):
        scalar = self._get_scalar_arithmetic_entry_ids()
        if scalar is not None:
            return scalar[0]
        signed = self._get_signed_arithmetic_entry_ids()
        if signed is not None:
            return signed
        return np.asarray(self._get_orbit_canonical_info()["entry_ids"], dtype=np.int64)

    def _get_invariant_entry_info(self):
        fast = self._get_scalar_arithmetic_invariant_entry_info()
        if fast is not None:
            return fast
        signed = self._get_signed_arithmetic_entry_ids()
        if signed is None:
            return self._get_orbit_canonical_info()
        return self._cached_orbit(
            _ARITHMETIC_INVARIANT_CACHE,
            ("signed-arithmetic", self._orbit_cache_key()),
            lambda: {
                "kind": "signed-arithmetic-orbit",
                "entry_ids": signed,
                **self._entry_index_arrays(signed),
            },
        )

    def reconstruct_full_table_from_symmetry(self, canonical_data=None):
        """Reconstruct full table data from orbit-canonical representatives."""
        structure = self._get_orbit_structure()
        orbit_info = None if structure is not None else self._get_orbit_canonical_info()
        entry_ids = (
            np.asarray(orbit_info["entry_ids"], dtype=np.int64)
            if orbit_info is not None
            else np.sort(self._get_invariant_entry_ids())
        )
        if canonical_data is None:
            rep_vals = self.get_entry_data_for_full_indices(entry_ids)
        else:
            cdata = np.asarray(canonical_data, dtype=self.dtype)
            if cdata.shape[0] == self._full_entry_count():
                rep_vals = cdata[entry_ids]
            elif cdata.shape[0] == len(entry_ids):
                rep_vals = cdata
            else:
                raise ValueError(
                    "canonical_data must be indexed by full table entry ids or "
                    f"by orbit representatives; expected length {self._full_entry_count()} "
                    f"or {len(entry_ids)}, got {cdata.shape[0]}"
                )

        if orbit_info is None:
            assert structure is not None
            return unfold_reduced_entries(structure, entry_ids, np.asarray(rep_vals, dtype=self.dtype))

        c_ids = np.asarray(orbit_info["canonical_entry_ids"], dtype=np.int64)
        c_scales = np.asarray(orbit_info["canonical_scales"], dtype=self.dtype)
        pos = np.searchsorted(entry_ids, c_ids)
        if np.any(pos >= len(entry_ids)) or not np.array_equal(entry_ids[pos], c_ids):
            raise RuntimeError("orbit canonical IDs are not present in representatives")
        return c_scales * rep_vals[pos]

    def get_symmetry_reduction_diagnostics(self, reference_data=None):
        """Return paper-facing symmetry-reduction counts and reconstruction errors."""
        info = self._get_orbit_canonical_info()
        entry_ids = np.asarray(info["entry_ids"], dtype=np.int64)
        c_ids = np.asarray(info["canonical_entry_ids"], dtype=np.int64)
        c_scales = np.asarray(info["canonical_scales"], dtype=self.dtype)
        signs = np.real(c_scales).astype(np.float64)

        full_cnt, rep_cnt = int(len(c_ids)), int(len(entry_ids))
        _, orbit_sizes = np.unique(c_ids, return_counts=True)
        sz_vals, sz_cnts = np.unique(orbit_sizes, return_counts=True)

        if reference_data is None and not self.table_data_is_symmetry_reduced:
            reference_data = self.data
        max_err = l2_err = None
        if reference_data is not None:
            ref = np.asarray(reference_data, dtype=self.dtype)
            if ref.shape[0] != full_cnt:
                raise ValueError(
                    f"reference_data must be indexed by full table entry ids; "
                    f"expected length {full_cnt}, got {ref.shape[0]}"
                )
            if np.all(np.isfinite(ref[c_ids])) and np.all(np.isfinite(ref)):
                errs = np.abs(self.reconstruct_full_table_from_symmetry(ref) - ref)
                max_err = float(np.max(errs))
                l2_err = float(np.linalg.norm(errs))

        itemsize = np.dtype(self.dtype).itemsize
        return SymmetryReductionDiagnostics(
            full_entry_count=full_cnt,
            representative_count=rep_cnt,
            compression_ratio=float(full_cnt / rep_cnt),
            orbit_size_histogram=tuple(
                (int(s), int(c)) for s, c in zip(sz_vals.tolist(), sz_cnts.tolist(), strict=True)
            ),
            sign_metadata_count=int(np.count_nonzero(~np.isclose(signs, 1.0))),
            negative_scale_count=int(np.count_nonzero(signs < 0)),
            unreduced_payload_bytes=int(full_cnt * itemsize),
            reconstructed_payload_bytes=int(rep_cnt * itemsize),
            metadata_payload_bytes=int(c_ids.nbytes + c_scales.nbytes),
            max_reconstruction_error=max_err,
            l2_reconstruction_error=l2_err,
        )

    @memoize_method
    def _get_case_target_points(self):
        dt = self._get_geom_dtype()
        q_offsets = (np.asarray(self.q_points, dtype=dt) - np.asarray(self.center, dtype=dt)).T
        cvecs = np.asarray(self.interaction_case_vecs, dtype=dt)  # (n_cases, dim)
        max_abs = np.max(np.abs(cvecs), axis=1)
        sizes = np.where(max_abs == 0, dt(1), np.max(np.abs(cvecs) - 2.0, axis=1) / 2.0).astype(dt)
        cntrs = 0.5 * self.source_box_extent + cvecs * (self.source_box_extent / 4.0)  # (n_cases, dim)
        return (cntrs.T[:, :, None] + sizes[None, :, None] * q_offsets[:, None, :]).astype(dt)

    def _get_all_mode_axes(self):
        return gallery._decode_mode_axes_cached(self.n_q_points, self.quad_order, self.dim)

    def _symmetry_source_direction_key(self, symmetry_source_direction=None):
        direction = self.symmetry_source_direction if symmetry_source_direction is None else symmetry_source_direction
        if direction is None:
            return None
        arr = np.asarray(direction, dtype=np.float64).ravel()
        if arr.size != int(self.dim):
            raise ValueError(
                f"symmetry_source_direction has incompatible shape {arr.shape}; expected ({int(self.dim)},)"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("symmetry_source_direction must contain only finite values")
        return tuple(float(v) for v in arr.tolist())

    def _get_online_symmetry_maps(self, symmetry_source_direction=None):
        return self._get_online_symmetry_maps_cached(
            self._symmetry_source_direction_key(symmetry_source_direction)
        )

    def _get_orbit_reconstruction_maps(self, symmetry_source_direction=None):
        return self._get_orbit_reconstruction_maps_cached(
            self._symmetry_source_direction_key(symmetry_source_direction)
        )

    def _get_orbit_reconstruction_maps_cached(self, direction_key):
        runtime_dir = None
        if direction_key is not None:
            runtime_dir = np.asarray(direction_key, dtype=np.float64)
            if runtime_dir.shape != (int(self.dim),):
                raise ValueError(
                    f"symmetry_source_direction has incompatible shape {runtime_dir.shape}; "
                    f"expected ({int(self.dim)},)"
                )
        self._attach_directional_symmetry_metadata(self.integral_knl, runtime_dir)

        enc_base = getattr(self.case_encode, "_base", None)
        enc_shift = getattr(self.case_encode, "_shift", None)
        use_global = enc_base is not None and enc_shift is not None
        gkey = (
            ("recon-maps", self._orbit_cache_key(direction_key), enc_base, enc_shift)
            if use_global
            else None
        )
        ikey = ("recon-maps-local", direction_key)
        if ikey in self._orbit_info_cache:
            return self._orbit_info_cache[ikey]
        if gkey is not None:
            cached = _ORBIT_RECONSTRUCTION_MAPS_CACHE.get(gkey)
            if cached is not None:
                self._orbit_info_cache[ikey] = cached
                return cached

        all_axes = self._get_all_mode_axes()
        axes_flip = (self.quad_order - 1) - all_axes
        weights = np.array(
            [self.quad_order ** (self.dim - 1 - i) for i in range(self.dim)], dtype=np.int64
        )
        case_vecs = np.asarray(self.interaction_case_vecs, dtype=np.int32)
        constraint, sign_eval = _kernel_symmetry_meta(self.integral_knl)

        mode_maps, case_maps, t_signs, t_sigs = [], [], [], []
        for st in product((-1, 1), repeat=self.dim):
            sgn = np.asarray(st, dtype=np.int32)
            for pt in permutations(range(self.dim)):
                if not constraint(st, pt):
                    continue
                perm = np.asarray(pt, dtype=np.int32)
                s_p = sgn[perm]
                mapped = np.where((s_p < 0)[None, :], axes_flip[:, perm], all_axes[:, perm])
                mode_maps.append((mapped @ weights).astype(np.int32))
                mapped_cvecs = (case_vecs * sgn)[:, perm]
                encoded = gallery._encode_case_vecs(self, mapped_cvecs)
                case_maps.append(self.case_indices[encoded].astype(np.int32))
                ts = int(sign_eval(st, pt))
                if ts not in (-1, 1):
                    raise RuntimeError(f"kernel symmetry transform sign must be +/-1, got {ts}")
                t_signs.append(ts)
                t_sigs.append((tuple(int(v) for v in st), tuple(int(v) for v in pt)))

        if not mode_maps:
            mode_maps = [np.arange(self.n_q_points, dtype=np.int32)]
            case_maps = [np.arange(self.n_cases, dtype=np.int32)]
            t_signs = [1]
            t_sigs = [((1,) * self.dim, tuple(range(self.dim)))]

        res = {
            "transform_qpoint_map": np.ascontiguousarray(np.vstack(mode_maps), dtype=np.int32),
            "transform_case_map": np.ascontiguousarray(np.vstack(case_maps), dtype=np.int32),
            "transform_signs": np.asarray(t_signs, dtype=np.int8),
            "transform_signatures": tuple(t_sigs),
        }
        if gkey is not None:
            _ORBIT_RECONSTRUCTION_MAPS_CACHE[gkey] = res
        self._orbit_info_cache[ikey] = res
        return res

    def _get_online_symmetry_maps_cached(self, direction_key):
        rmaps = self._get_orbit_reconstruction_maps_cached(direction_key)
        enc_base = getattr(self.case_encode, "_base", None)
        enc_shift = getattr(self.case_encode, "_shift", None)
        gkey = (
            ("online-maps", self._orbit_cache_key(direction_key), enc_base, enc_shift)
            if enc_base is not None and enc_shift is not None
            else None
        )
        ikey = ("online-maps-local", direction_key)
        if ikey in self._orbit_info_cache:
            return self._orbit_info_cache[ikey]
        if gkey is not None:
            cached = _ONLINE_SYMMETRY_MAPS_CACHE.get(gkey)
            if cached is not None:
                self._orbit_info_cache[ikey] = cached
                return cached

        t_qmap, t_cmap = rmaps["transform_qpoint_map"], rmaps["transform_case_map"]
        t_signs, t_sigs = rmaps["transform_signs"], rmaps["transform_signatures"]
        if len(t_signs) == 0:
            raise RuntimeError("failed to select online symmetry transform")
        tie = [
            (0 if int(t_signs[i]) > 0 else 1, t_sigs[i][1], tuple(0 if v > 0 else 1 for v in t_sigs[i][0]))
            for i in range(len(t_signs))
        ]
        best_idx = np.array(
            [min(range(len(t_signs)), key=lambda i: (int(t_qmap[i, sm]), tie[i])) for sm in range(self.n_q_points)],
            dtype=np.intp,
        )
        res = {
            "mode_qpoint_map": np.ascontiguousarray(t_qmap[best_idx], dtype=np.int32),
            "mode_case_map": np.ascontiguousarray(t_cmap[best_idx], dtype=np.int32),
            "mode_case_scale": np.broadcast_to(
                t_signs[best_idx, None], (self.n_q_points, self.n_cases)
            ).astype(np.int8, copy=True),
        }
        if gkey is not None:
            _ONLINE_SYMMETRY_MAPS_CACHE[gkey] = res
        self._orbit_info_cache[ikey] = res
        return res

    def _get_orbit_canonical_info(self):
        """Canonicalize (source_mode, target_mode, case) under full group action."""
        key = self._orbit_cache_key()
        if key in self._orbit_info_cache:
            return self._orbit_info_cache[key]
        cached = _ORBIT_CANONICAL_CACHE.get(key)
        if cached is not None:
            self._orbit_info_cache[key] = cached
            return cached

        n_entries = self.n_cases * self.n_pairs
        n_q_i64, n_pairs_i64 = np.int64(self.n_q_points), np.int64(self.n_pairs)
        rmaps = self._get_orbit_reconstruction_maps()
        mode_maps = rmaps["transform_qpoint_map"]
        case_maps = np.asarray(rmaps["transform_case_map"], dtype=np.int64)
        t_signs = [np.int8(s) for s in rmaps["transform_signs"]]

        mapped_pairs = [
            (mode_maps[g].astype(np.int64)[:, None] * n_q_i64 + mode_maps[g].astype(np.int64)[None, :]).ravel()
            for g in range(len(mode_maps))
        ]
        id_pairs = np.arange(n_pairs_i64, dtype=np.int64)
        closed = gallery._transform_maps_are_closed(
            mode_maps, case_maps, signatures=rmaps["transform_signatures"]
        )

        canon_ids = np.empty(n_entries, dtype=np.int64)
        best_signs = np.empty(n_entries, dtype=np.int8)
        canon_chunks: list[np.ndarray] = []
        for cid in range(self.n_cases):
            c_imgs = case_maps[:, cid]
            c_min = min(cid, int(np.min(c_imgs)))
            best_pair = np.full(int(n_pairs_i64), n_pairs_i64, dtype=np.int64) if c_min < cid else id_pairs.copy()
            best_sgn = np.ones(int(n_pairs_i64), dtype=np.int8)
            matching = np.flatnonzero(c_imgs == c_min)
            if c_min < cid and matching.size == 1:
                g0 = int(matching[0])
                best_pair = mapped_pairs[g0]
                best_sgn.fill(t_signs[g0])
            else:
                for g_raw in matching.tolist():
                    mp = mapped_pairs[g_raw]
                    better = mp < best_pair
                    if np.any(better):
                        best_pair = np.where(better, mp, best_pair)
                        best_sgn = np.where(better, t_signs[g_raw], best_sgn)
            base = cid * int(n_pairs_i64)
            chunk = np.int64(c_min) * n_pairs_i64 + best_pair
            canon_ids[base : base + int(n_pairs_i64)] = chunk
            best_signs[base : base + int(n_pairs_i64)] = best_sgn
            if closed and c_min == cid:
                canon_chunks.append(np.unique(chunk))

        inv_ids = (
            (np.concatenate(canon_chunks) if canon_chunks else np.empty(0, dtype=np.int64))
            if closed
            else np.unique(canon_ids)
        )
        res = {
            "entry_ids": inv_ids,
            "canonical_entry_ids": canon_ids,
            "canonical_scales": best_signs.astype(self.dtype),
            **self._entry_index_arrays(inv_ids),
        }
        _ORBIT_CANONICAL_CACHE[key] = res
        self._orbit_info_cache[key] = res
        return res

    @staticmethod
    def _attach_directional_symmetry_metadata(kernel, source_direction):
        seen, stack = set(), [kernel]
        while stack:
            knl = stack.pop()
            if knl is None or id(knl) in seen:
                continue
            seen.add(id(knl))
            if knl.__class__.__name__ == "DirectionalSourceDerivative":
                try:
                    if source_direction is None:
                        if hasattr(knl, "_volumential_source_direction"):
                            delattr(knl, "_volumential_source_direction")
                    else:
                        setattr(knl, "_volumential_source_direction", source_direction)
                except Exception:
                    pass
            for attr in ("inner_kernel", "kernel", "_kernel", "__wrapped__"):
                child = getattr(knl, attr, None)
                if child is not None:
                    stack.append(child)

    # }}}

    # {{{ Duffy radial builders (scalar & batched Loopy)

    def compute_table_entry_duffy_radial(
        self,
        entry_id,
        radial_rule="tanh-sinh-fast",
        deg_theta=20,
        radial_quad_order=61,
        mp_dps=50,
    ):
        """Compute one near-field table entry via scalar Duffy-radial quadrature."""
        if self.kernel_func is None:
            if self.integral_knl is None:
                raise ValueError("scalar DuffyRadial quadrature requires kernel_func or sumpy_kernel")
            try:
                self.kernel_func = sumpy_kernel_to_lambda(self.integral_knl)
            except Exception as exc:
                raise RuntimeError(
                    "failed to derive kernel_func from sumpy_kernel for scalar DuffyRadial quadrature"
                ) from exc

        kfunc = self.kernel_func
        info = self.decode_index(entry_id)
        mode = self.get_mode(info["source_mode_index"])
        tgt = self.find_target_point(info["target_point_index"], info["case_index"])
        t_minus_s = _kernel_uses_target_minus_source_displacement(self.integral_knl)

        def integrand(*coords):
            shifted = [
                (tgt[i] - coords[i]) if t_minus_s else (coords[i] - tgt[i])
                for i in range(self.dim)
            ]
            return mode(*coords) * kfunc(*shifted)

        if self.dim == 2:
            integral, _ = squad.box_quad_duffy_radial(
                func=integrand, a=0, b=self.source_box_extent, c=0, d=self.source_box_extent,
                singular_point=tgt, args=(), radial_rule=radial_rule,
                deg_theta=deg_theta, radial_quad_order=radial_quad_order, mp_dps=mp_dps,
            )
        else:
            integral, _ = squad.box_quad_duffy_radial_nd(
                func=integrand, bounds=[(0.0, self.source_box_extent)] * self.dim,
                singular_point=tgt, args=(), radial_rule=radial_rule,
                deg_regular=deg_theta, radial_quad_order=radial_quad_order, mp_dps=mp_dps,
            )
        return (entry_id, integral)

    def _record_build_routing(self, routing, reason=None):
        routing = str(routing)
        if routing not in DUFFY_BUILD_ROUTINGS:
            raise ValueError(
                f"unknown DuffyRadial build routing {routing!r}; expected one of {', '.join(DUFFY_BUILD_ROUTINGS)}"
            )
        self.build_routing = routing
        self.build_fallback_reason = None if reason is None else str(reason)
        self.builder_revision = DUFFY_BUILDER_REVISION

    def _supports_batched_duffy_builder(self):
        return self.integral_knl is not None

    def _scalar_duffy_fallback_is_safe(self):
        if self.integral_knl is None:
            return True
        get_base = getattr(self.integral_knl, "get_base_kernel", None)
        if get_base is None:
            return True
        try:
            return get_base() is self.integral_knl
        except Exception:
            return False

    def _iter_kernel_wrapper_chain(self):
        knl = self.integral_knl
        while knl is not None:
            yield knl
            knl = getattr(knl, "inner_kernel", None)

    def _directional_source_names(self):
        names, seen = [], set()
        for knl in self._iter_kernel_wrapper_chain():
            if knl.__class__.__name__ == "DirectionalSourceDerivative":
                nm = str(getattr(knl, "dir_vec_name", ""))
                if nm and nm not in seen:
                    names.append(nm)
                    seen.add(nm)
        return tuple(names)

    def _has_directional_source_wrapper(self):
        return bool(self._directional_source_names())

    def _directional_source_component_names(self):
        return tuple(f"{nm}{ax}" for nm in self._directional_source_names() for ax in range(self.dim))

    def _extract_integral_kernel_runtime_kwargs(self, kwargs):
        get_args = getattr(self.integral_knl, "get_args", None) if self.integral_knl is not None else None
        if get_args is None:
            return {}
        kernel_kwargs, required = {}, []
        for karg in get_args():
            name = getattr(getattr(karg, "loopy_arg", None), "name", None)
            if not name:
                continue
            required.append(name)
            if name in kwargs:
                val = kwargs[name]
                if not isinstance(val, numbers.Number) or not np.isfinite(val):
                    raise TypeError(
                        f"Invalid kernel parameter value for DuffyRadial table build: "
                        f"{name}={val!r} (expected finite numeric scalar)"
                    )
                kernel_kwargs[name] = val

        def _real_scalar(name, val):
            if isinstance(val, np.ndarray):
                flat = val.ravel()
                if flat.size != 1:
                    raise TypeError(
                        f"Invalid directional source parameter value for DuffyRadial "
                        f"table build: {name} has {flat.size} entries (expected scalar)"
                    )
                val = flat[0]
            if not isinstance(val, numbers.Number):
                raise TypeError(
                    f"Invalid directional source parameter value for DuffyRadial "
                    f"table build: {name}={val!r} (expected numeric scalar)"
                )
            vc = np.complex128(val)
            if not np.isfinite(vc) or not np.isclose(np.imag(vc), 0.0):
                raise TypeError(
                    f"Invalid directional source parameter value for DuffyRadial "
                    f"table build: {name}={val!r} (expected finite real scalar)"
                )
            return float(np.real(vc))

        for dname in self._directional_source_names():
            cnames = [f"{dname}{ax}" for ax in range(self.dim)]
            has_vec, has_comps = dname in kwargs, [n in kwargs for n in cnames]
            if has_vec and any(has_comps):
                raise TypeError(
                    f"Directional source parameters for DuffyRadial table build are ambiguous "
                    f"for {dname!r}; provide either {dname!r} or component-wise entries, not both"
                )
            if has_vec:
                raw = np.asarray(kwargs[dname])
                if np.iscomplexobj(raw):
                    imag = np.imag(np.asarray(raw, dtype=np.complex128)).ravel()
                    if imag.size and not np.all(np.isclose(imag, 0.0)):
                        raise TypeError(
                            f"Invalid directional source parameter value for DuffyRadial "
                            f"table build: {dname!r} must be real"
                        )
                    raw = np.real(raw)
                vec = np.asarray(raw, dtype=np.float64).ravel()
                if vec.size != self.dim:
                    raise ValueError(
                        f"Invalid directional source parameter value for DuffyRadial "
                        f"table build: {dname!r} must have length {self.dim}, got {vec.size}"
                    )
                if not np.all(np.isfinite(vec)):
                    raise TypeError(
                        f"Invalid directional source parameter value for DuffyRadial "
                        f"table build: {dname!r} must contain finite values"
                    )
                for ax, cname in enumerate(cnames):
                    kernel_kwargs[cname] = float(vec[ax])
            elif all(has_comps):
                for cname in cnames:
                    kernel_kwargs[cname] = _real_scalar(cname, kwargs[cname])
            else:
                missing_c = [n for ok, n in zip(has_comps, cnames, strict=True) if not ok]
                raise ValueError(
                    f"Missing directional source parameter value(s) for DuffyRadial "
                    f"table build: {', '.join(missing_c)}"
                )

        missing = sorted(n for n in required if n not in kernel_kwargs)
        if missing:
            raise ValueError(
                f"Missing required kernel parameter value(s) for DuffyRadial table build: {', '.join(missing)}"
            )
        return kernel_kwargs

    def _get_fused_invariant_duffy_table_program(self, queue, n_entries, n_nodes):
        del queue, n_entries, n_nodes
        return self._get_fused_invariant_duffy_table_program_cached()

    @memoize_method
    def _get_fused_invariant_duffy_table_program_cached(self, target: str = "c"):
        return duffy_quad_accum_schedule(
            self.dim,
            self.quad_order,
            np.dtype(self._get_geom_dtype()).str,
            np.dtype(self._get_batched_accumulation_dtype()).str,
            target=target,
        )

    @memoize_method
    def _get_duffy_radial_node_data(self, radial_rule, regular_quad_order, radial_quad_order, mp_dps):
        dt, dim = self._get_geom_dtype(), self.dim
        if dim == 1:
            reg_n, reg_w = np.zeros((1, 0), dtype=dt), np.ones(1, dtype=dt)
        else:
            rn, rw = squad._duffy_regular_nodes_weights(dim - 1, regular_quad_order)
            reg_n, reg_w = np.asarray(rn, dtype=dt), np.asarray(rw, dtype=dt)
        rho_n, rho_w = squad._duffy_radial_nodes_weights(radial_rule, radial_quad_order, mp_dps)
        rho_n, rho_w = np.asarray(rho_n, dtype=dt), np.asarray(rho_w, dtype=dt)

        sign_vecs = np.asarray(list(product((-1.0, 1.0), repeat=dim)), dtype=dt)
        axis_perms = list(permutations(range(dim)))
        n_reg, n_rho = len(reg_w), len(rho_w)
        n_cone = n_reg * n_rho

        u_ord = np.empty((dim, n_reg, n_rho), dtype=dt)
        u_ord[0] = rho_n[None, :]
        for k in range(1, dim):
            u_ord[k] = u_ord[k - 1] * reg_n[:, k - 1 : k]
        u_ord = u_ord.reshape(dim, n_cone)

        jac = (rho_n[None, :] ** (dim - 1)) * (reg_w[:, None] * rho_w[None, :])
        for k in range(1, dim - 1):
            jac = jac * (reg_n[:, k - 1 : k] ** (dim - 1 - k))
        jac = jac.reshape(n_cone)

        n_perms, n_signs = len(axis_perms), len(sign_vecs)
        u_perms = np.empty((dim, n_perms, n_cone), dtype=dt)
        for ip, perm in enumerate(axis_perms):
            for k, ax in enumerate(perm):
                u_perms[ax, ip] = u_ord[k]
        u_per_sign = u_perms.reshape(dim, n_perms * n_cone)
        return {
            "n_nodes": n_signs * n_perms * n_cone,
            "node_u": np.ascontiguousarray(np.tile(u_per_sign, (1, n_signs)), dtype=dt),
            "node_sign": np.ascontiguousarray(np.repeat(sign_vecs.T, n_perms * n_cone, axis=1), dtype=dt),
            "node_jac_base": np.ascontiguousarray(np.tile(jac, n_signs * n_perms), dtype=dt),
            "n_cone_nodes": n_perms * n_cone,
            "cone_u": np.ascontiguousarray(u_per_sign, dtype=dt),
            "cone_jac_base": np.ascontiguousarray(np.tile(jac, n_perms), dtype=dt),
            "sign_vectors": sign_vecs,
        }

    def _batched_duffy_values_for_local_indices(
        self, queue, invariant_info, local_entry_indices,
        radial_rule, regular_quad_order, radial_quad_order, mp_dps, kernel_kwargs=None,
    ):
        from loopty import Rows

        from volumential._runtime.native_c_backend import native_c_available

        idx = np.asarray(local_entry_indices, dtype=np.int64)
        if idx.size == 0:
            return np.empty(0, dtype=self.dtype)
        nd = self._get_duffy_radial_node_data(radial_rule, regular_quad_order, radial_quad_order, mp_dps)
        dt = np.dtype(self._get_geom_dtype())
        acc_dt = np.dtype(self._get_batched_accumulation_dtype())
        cases = invariant_info["case_indices"][idx]
        tpts = invariant_info["target_point_indices"][idx]
        mode_axes = invariant_info["mode_axes"][idx]

        tgt_keys = cases.astype(np.int64) * np.int64(self.n_q_points) + tpts.astype(np.int64)
        order = np.argsort(tgt_keys, kind="stable")
        skeys = tgt_keys[order]
        tgt_mode_starts = np.flatnonzero(
            np.concatenate(([True], skeys[1:] != skeys[:-1], [True]))
        ).astype(np.int32)
        first = order[tgt_mode_starts[:-1]]
        target_points = np.ascontiguousarray(
            self._get_case_target_points()[:, cases[first], tpts[first]], dtype=dt
        )
        decomp = np.ascontiguousarray(np.clip(target_points, 0.0, self.source_box_extent), dtype=dt)
        extent = dt.type(self.source_box_extent)
        svecs = nd["sign_vectors"]
        lens_all = np.where(svecs[None, :, :] < 0, decomp.T[:, None, :], extent - decomp.T[:, None, :])
        active_orth = np.all(lens_all > 0, axis=2)
        tgt_orth_starts = np.zeros(len(tgt_mode_starts), dtype=np.int32)
        tgt_orth_starts[1:] = np.cumsum(np.sum(active_orth, axis=1, dtype=np.int32), dtype=np.int32)
        ti, si = np.nonzero(active_orth)
        xi, bw = self._get_barycentric_data()
        xi = np.ascontiguousarray(xi, dtype=dt)
        bw = np.ascontiguousarray(bw, dtype=dt)
        interp_tol = dt.type(8.0 * np.finfo(dt).eps * float(self.source_box_extent))

        orth_signs_all = np.ascontiguousarray(svecs[si].T, dtype=dt)
        orth_lens_all = np.ascontiguousarray(lens_all[ti, si].T, dtype=dt)
        cone_u = np.ascontiguousarray(nd["cone_u"], dtype=dt)
        cone_jac = np.ascontiguousarray(nd["cone_jac_base"], dtype=dt)
        mode_i_sorted = np.ascontiguousarray(mode_axes[order].T, dtype=np.int32)

        n_targets = len(tgt_mode_starts) - 1
        n_nodes = int(cone_u.shape[1])
        t_minus_s = _kernel_uses_target_minus_source_displacement(self.integral_knl)
        kfunc = _get_duffy_kernel_evaluator(self.integral_knl, self.dim, kernel_kwargs)

        # Prefer Loopty Native-C on CPU/host; fall back to OpenCL on non-CPU queues
        # or native NumPy if no C compiler is present.
        is_gpu_cl = (
            isinstance(queue, cl.CommandQueue)
            and hasattr(queue, "device")
            and not bool(queue.device.type & cl.device_type.CPU)
        )
        use_native_c = native_c_available() and not is_gpu_cl
        use_opencl = (not use_native_c) and isinstance(queue, cl.CommandQueue)
        if use_native_c:
            knl_exec = _compile_duffy_quad_accum_native_c(
                self.dim, self.quad_order, dt.str, acc_dt.str
            )
            sched_ocl = None
        elif use_opencl:
            knl_exec = None
            sched_ocl = duffy_quad_accum_schedule(
                self.dim, self.quad_order, dt.str, acc_dt.str, target="opencl"
            )
        else:
            knl_exec = None
            sched_ocl = duffy_quad_accum_schedule(
                self.dim, self.quad_order, dt.str, acc_dt.str, target="c"
            )

        out_sorted = np.empty(int(idx.size), dtype=acc_dt)
        max_orth_per_chunk = max(1, _DUFFY_CHUNK_MAX_EVALS // max(1, n_nodes))
        t_beg = 0
        while t_beg < n_targets:
            t_end = t_beg + 1
            while t_end < n_targets and (
                int(tgt_orth_starts[t_end + 1]) - int(tgt_orth_starts[t_beg])
                <= max_orth_per_chunk
            ):
                t_end += 1

            o_beg = int(tgt_orth_starts[t_beg])
            o_end = int(tgt_orth_starts[t_end])
            m_beg = int(tgt_mode_starts[t_beg])
            m_end = int(tgt_mode_starts[t_end])
            n_orth_c = o_end - o_beg
            n_entries_c = m_end - m_beg

            if n_orth_c == 0:
                out_sorted[m_beg:m_end] = 0
                t_beg = t_end
                continue

            orth_off = np.ascontiguousarray(
                tgt_orth_starts[t_beg : t_end + 1] - o_beg, dtype=np.int64
            )
            mode_off = np.ascontiguousarray(
                tgt_mode_starts[t_beg : t_end + 1] - m_beg, dtype=np.int64
            )
            orth_ids_vals = np.arange(n_orth_c, dtype=np.int32)
            orth_signs_c = orth_signs_all[:, o_beg:o_end]
            orth_lens_c = orth_lens_all[:, o_beg:o_end]
            ti_c = ti[o_beg:o_end] - t_beg

            # Evaluate the symbolic sumpy kernel on active quadrature displacements.
            orth_vol = np.prod(orth_lens_c, axis=0)
            disp_axes = []
            r2 = np.zeros((n_orth_c, n_nodes), dtype=dt)
            for ax in range(self.dim):
                q_ax = (
                    decomp[ax, t_beg + ti_c, None]
                    + (orth_signs_c[ax] * orth_lens_c[ax])[:, None] * cone_u[ax, None, :]
                )
                tp_ax = target_points[ax, t_beg + ti_c, None]
                d_ax = (tp_ax - q_ax) if t_minus_s else (q_ax - tp_ax)
                disp_axes.append(d_ax)
                r2 += d_ax * d_ax
            active = r2 > 0
            kw_chunk = np.zeros((n_orth_c, n_nodes), dtype=acc_dt)
            if np.any(active):
                raw_k = kfunc(*(d_ax[active] for d_ax in disp_axes))
                kvals = np.broadcast_to(np.asarray(raw_k), (int(np.count_nonzero(active)),))
                if np.issubdtype(acc_dt, np.floating) and np.iscomplexobj(kvals):
                    imag_max = float(np.max(np.abs(np.imag(kvals))))
                    real_scale = max(1.0, float(np.max(np.abs(np.real(kvals)))))
                    if imag_max > 256.0 * np.finfo(np.float64).eps * real_scale:
                        raise RuntimeError(
                            f"Batched DuffyRadial kernel produced complex values "
                            f"(max imag {imag_max:.3e}) for real dtype {acc_dt}"
                        )
                    kvals = np.real(kvals)
                w_all = orth_vol[:, None] * cone_jac[None, :]
                kw_chunk[active] = kvals.astype(acc_dt, copy=False) * w_all[active]

            is_complex_acc = acc_dt.kind == "c"
            if is_complex_acc:
                real_acc_dt = np.real(np.empty(0, dtype=acc_dt)).dtype
                res_re = np.empty(n_entries_c, dtype=real_acc_dt)
                res_im = np.empty(n_entries_c, dtype=real_acc_dt)
                call_kw = {
                    "orth_ids": Rows(orth_ids_vals, offsets=orth_off),
                    "kw_re": np.ascontiguousarray(kw_chunk.real, dtype=real_acc_dt),
                    "kw_im": np.ascontiguousarray(kw_chunk.imag, dtype=real_acc_dt),
                    "result_re": Rows(res_re, offsets=mode_off),
                    "result_im": Rows(res_im, offsets=mode_off),
                }
            else:
                res_chunk = np.empty(n_entries_c, dtype=acc_dt)
                call_kw = {
                    "orth_ids": Rows(orth_ids_vals, offsets=orth_off),
                    "kw": np.ascontiguousarray(kw_chunk, dtype=acc_dt),
                    "result": Rows(res_chunk, offsets=mode_off),
                }
            if self.quad_order > 1:
                call_kw.update(
                    {
                        "interp_nodes": xi,
                        "bary_w": bw,
                        "interp_tol": interp_tol,
                    }
                )
                for ax in range(self.dim):
                    call_kw[f"decomp_{ax}"] = np.ascontiguousarray(decomp[ax, t_beg:t_end], dtype=dt)
                    call_kw[f"orth_s{ax}"] = np.ascontiguousarray(orth_signs_c[ax], dtype=dt)
                    call_kw[f"orth_l{ax}"] = np.ascontiguousarray(orth_lens_c[ax], dtype=dt)
                    call_kw[f"cone_u{ax}"] = np.ascontiguousarray(cone_u[ax], dtype=dt)
                    call_kw[f"mode_i{ax}"] = Rows(
                        np.ascontiguousarray(mode_i_sorted[ax, m_beg:m_end], dtype=np.int32),
                        offsets=mode_off,
                    )

            if knl_exec is not None:
                knl_exec(**call_kw)
                if is_complex_acc:
                    res_chunk = res_re + 1j * res_im
            elif use_opencl and sched_ocl is not None:
                import pyopencl.array as cla

                cl_kw = {}
                for k_arg, v_arg in call_kw.items():
                    if isinstance(v_arg, Rows):
                        cl_kw[k_arg] = Rows(
                            cla.to_device(queue, v_arg.values),
                            offsets=cla.to_device(queue, v_arg.offsets),
                        )
                    elif isinstance(v_arg, np.ndarray):
                        cl_kw[k_arg] = cla.to_device(queue, v_arg)
                    else:
                        cl_kw[k_arg] = v_arg
                sched_ocl.launch(queue, **cl_kw)
                if is_complex_acc:
                    res_chunk = (
                        cl_kw["result_re"].values.get(queue)
                        + 1j * cl_kw["result_im"].values.get(queue)
                    )
                else:
                    res_chunk = cl_kw["result"].values.get(queue)
            else:
                assert sched_ocl is not None
                if is_complex_acc:
                    # Direct NumPy fallback invokes the unsplit @kernel.
                    np_kw = {
                        k_arg: v_arg
                        for k_arg, v_arg in call_kw.items()
                        if k_arg not in ("kw_re", "kw_im", "result_re", "result_im")
                    }
                    res_chunk = np.empty(n_entries_c, dtype=acc_dt)
                    np_kw["kw"] = np.ascontiguousarray(kw_chunk, dtype=acc_dt)
                    np_kw["result"] = Rows(res_chunk, offsets=mode_off)
                    sched_ocl.kernel(**np_kw)
                else:
                    sched_ocl.kernel(**call_kw)

            out_sorted[m_beg:m_end] = res_chunk
            t_beg = t_end

        out = np.empty_like(out_sorted)
        out[order] = out_sorted
        return self._entry_values_in_table_dtype(out, "Batched DuffyRadial kernel")

    def _entry_values_in_table_dtype(self, values, producer):
        vals = np.asarray(values)
        if np.issubdtype(np.dtype(self.dtype), np.floating) and np.iscomplexobj(vals):
            imag_max = float(np.max(np.abs(np.imag(vals)))) if vals.size else 0.0
            real_scale = max(1.0, float(np.max(np.abs(np.real(vals))))) if vals.size else 1.0
            tol = 256.0 * np.finfo(np.float64).eps * real_scale
            if imag_max > tol:
                raise RuntimeError(
                    f"{producer} produced non-negligible imaginary component for real table dtype "
                    f"(max imag {imag_max:.3e}, tol {tol:.3e})"
                )
            vals = np.real(vals)
        return np.ascontiguousarray(vals, dtype=self.dtype)

    def build_table_via_duffy_radial_batched(
        self, queue, radial_rule="tanh-sinh-fast", deg_theta=20,
        radial_quad_order=61, mp_dps=50, kernel_kwargs=None,
    ):
        """Populate this table via the target-grouped batched OpenCL Duffy-radial kernel."""
        _require_integrable_duffy_kernel(self.integral_knl)
        t0 = time.perf_counter()
        if self.dim not in (1, 2, 3):
            raise NotImplementedError("batched DuffyRadial path currently supports dimensions 1-3")
        if self.integral_knl is None:
            raise ValueError("batched DuffyRadial path requires integral_knl")
        if not _is_sumpy_kernel_like(self.integral_knl):
            raise TypeError(
                "batched DuffyRadial path requires a sumpy-like integral_knl "
                "with get_expression/get_global_scaling_const"
            )
        if radial_rule == "adaptive":
            raise ValueError("batched DuffyRadial path does not support adaptive rule")

        t_inv0 = time.perf_counter()
        inv_info = self._get_invariant_entry_info()
        t_inv1 = time.perf_counter()
        inv_ids = inv_info["entry_ids"]
        n_entries = len(inv_ids)
        if n_entries == 0:
            self._record_build_routing("batched")
            self.is_built = True
            self._progress_step(_DUFFY_PROGRESS_STAGES)
            self.last_duffy_build_timings = {
                "invariant_info_s": t_inv1 - t_inv0, "quadrature_s": 0.0,
                "scatter_s": 0.0, "total_s": time.perf_counter() - t0, "n_entries": 0,
            }
            return

        t_q0 = time.perf_counter()
        host_vals = self._batched_duffy_values_for_local_indices(
            queue, inv_info, np.arange(n_entries, dtype=np.int64),
            radial_rule, deg_theta, radial_quad_order, mp_dps, kernel_kwargs=kernel_kwargs,
        )
        t_q1 = time.perf_counter()
        self._progress_step()
        t_s0 = time.perf_counter()
        self.set_reduced_table_data(inv_ids, host_vals)
        t_s1 = time.perf_counter()
        self._progress_step(2)
        self._record_build_routing("batched")
        self.is_built = True
        self.last_duffy_build_timings = {
            "invariant_info_s": t_inv1 - t_inv0, "quadrature_s": t_q1 - t_q0,
            "scatter_s": t_s1 - t_s0, "symmetry_fill_s": 0.0,
            "total_s": time.perf_counter() - t0, "n_entries": int(n_entries),
        }

    def build_normalizer_table(self, pb=None):
        """Build mode integrals on ``[0, source_box_extent]**2`` for 2D log-scaled kernels."""
        assert self.dim == 2
        rn, rw = np.polynomial.legendre.leggauss(self.quad_order)
        pts = 0.5 * self.source_box_extent * (rn + 1.0)
        wts = 0.5 * self.source_box_extent * rw
        xi = np.asarray([p[1] for p in self.q_points[: self.quad_order]], dtype=np.float64)
        tol = 1024 * np.finfo(np.float64).eps * max(1.0, self.source_box_extent)
        if np.allclose(xi, pts, atol=tol, rtol=0.0):
            w1d = wts.astype(self.dtype)
        else:
            bw = barycentric_lagrange_weights(xi)
            w1d = np.array(
                [np.dot(wts, evaluate_lagrange_basis_1d(xi, k, pts, weights=bw)) for k in range(self.quad_order)],
                dtype=self.dtype,
            )
        self.mode_normalizers[:] = np.multiply.outer(w1d, w1d).reshape(-1)
        if pb is not None:
            pb.progress(self.n_q_points)

    def _progress_step(self, nsteps=1):
        if self.pb is not None and nsteps > 0:
            self.pb.progress(nsteps)

    def _resolve_duffy_build_config(self, build_config, queue, kernel_kwargs=None):
        del queue, kernel_kwargs
        reg = (2 if self.dim == 1 else (16 if self.dim == 3 else 20)) if _is_auto_quad_order(build_config.regular_quad_order) else int(build_config.regular_quad_order)
        rad = (41 if self.dim == 1 else 61) if _is_auto_quad_order(build_config.radial_quad_order) else int(build_config.radial_quad_order)
        self.last_duffy_order_selection = {
            "selected_regular_quad_order": reg, "selected_radial_quad_order": rad,
        }
        return dataclass_replace(build_config, regular_quad_order=reg, radial_quad_order=rad)

    def _build_table_via_duffy_radial_scalar(
        self, radial_rule, deg_theta, radial_quad_order, mp_dps, kernel_kwargs=None,
    ):
        reset = bool(kernel_kwargs) and self.integral_knl is not None
        prev_fn = self.kernel_func
        if reset:
            self.kernel_func = sumpy_kernel_to_lambda(
                self.integral_knl, fallback_dim=self.dim, parameter_values=kernel_kwargs
            )
        try:
            t0 = time.perf_counter()
            inv_ids = [int(e) for e in self._get_invariant_entry_info()["entry_ids"]]
            t_inv = time.perf_counter()
            self._progress_step()
            vals = self._entry_values_in_table_dtype(
                [
                    self.compute_table_entry_duffy_radial(
                        e, radial_rule=radial_rule, deg_theta=deg_theta,
                        radial_quad_order=radial_quad_order, mp_dps=mp_dps,
                    )[1]
                    for e in inv_ids
                ],
                "Scalar DuffyRadial quadrature",
            )
            t_q = time.perf_counter()
            self._progress_step(2)
            self.set_reduced_table_data(inv_ids, vals)
            self.is_built = True
            self.last_duffy_build_timings = {
                "invariant_info_s": t_inv - t0, "quadrature_s": t_q - t_inv,
                "scatter_s": 0.0, "symmetry_fill_s": 0.0,
                "total_s": time.perf_counter() - t0, "n_entries": int(len(inv_ids)),
            }
        finally:
            if reset:
                self.kernel_func = prev_fn

    def build_table_via_duffy_radial(
        self, radial_rule="tanh-sinh-fast", regular_quad_order=20, radial_quad_order=61,
        mp_dps=50, queue=None, cl_ctx=None, build_config=None, kernel_extra_kwargs=None, **kwargs,
    ):
        """Populate this table via batched or scalar Duffy-radial quadrature."""
        _require_integrable_duffy_kernel(self.integral_knl)
        if build_config is None:
            build_config = DuffyBuildConfig(radial_rule, regular_quad_order, radial_quad_order, mp_dps)
        elif not isinstance(build_config, DuffyBuildConfig):
            raise TypeError("build_config must be a DuffyBuildConfig")

        if queue is not None and cl_ctx is not None and getattr(queue, "context", cl_ctx) != cl_ctx:
            raise ValueError("queue context does not match cl_ctx")
        if queue is None and cl_ctx is not None and self._supports_batched_duffy_builder():
            queue = cl.CommandQueue(cl_ctx)

        merged = dict(kwargs)
        if kernel_extra_kwargs is not None:
            if not isinstance(kernel_extra_kwargs, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            merged.update(kernel_extra_kwargs)
        kkw = self._extract_integral_kernel_runtime_kwargs(merged)
        cfg = self._resolve_duffy_build_config(build_config, queue=queue, kernel_kwargs=kkw)
        kname = self.integral_knl.__class__.__name__ if self.integral_knl is not None else "<no-sumpy-kernel>"
        logger.info(
            "[duffy:start] dim=%d q=%d kernel=%s level=%s extent=%.6g dtype=%s rule=%s regular_q=%s radial_q=%s",
            self.dim, self.quad_order, kname, getattr(self, "source_box_level", "n/a"),
            float(self.source_box_extent), np.dtype(self.dtype).name,
            cfg.radial_rule, cfg.regular_quad_order, cfg.radial_quad_order,
        )
        if self.pb is not None:
            self.pb.draw()

        nmlz_s = 0.0
        self.has_normalizers = self.dim == 2
        if self.has_normalizers:
            t0 = time.perf_counter()
            self.build_normalizer_table(pb=self.pb)
            nmlz_s = time.perf_counter() - t0

        def _run_scalar(mode_label, err_prefix, reason=None):
            if not self._scalar_duffy_fallback_is_safe():
                raise RuntimeError(
                    f"{err_prefix} for wrapped kernel {kname}; use a batched-capable "
                    "configuration to preserve wrapper postprocessing"
                )
            logger.info("[duffy:builder] mode=%s dim=%d kernel=%s", mode_label, self.dim, kname)
            ret = self._build_table_via_duffy_radial_scalar(
                cfg.radial_rule, int(cfg.regular_quad_order), int(cfg.radial_quad_order),
                cfg.mp_dps, kernel_kwargs=kkw,
            )
            self._record_build_routing(mode_label, reason=reason)
            return ret

        use_batched = False
        if cfg.radial_rule == "adaptive":
            ret = _run_scalar("scalar-adaptive", "Adaptive DuffyRadial scalar build is not supported")
        else:
            if self.integral_knl is None:
                raise ValueError("DuffyRadial loopy builder requires sumpy_kernel (integral_knl)")
            if cfg.radial_rule not in {"tanh-sinh-fast", "tanh-sinh"}:
                raise ValueError("DuffyRadial loopy builder supports only tanh-sinh and tanh-sinh-fast radial rules")
            use_batched = self._supports_batched_duffy_builder() and queue is not None
            if use_batched:
                try:
                    ret = self.build_table_via_duffy_radial_batched(
                        queue, radial_rule=cfg.radial_rule, deg_theta=int(cfg.regular_quad_order),
                        radial_quad_order=int(cfg.radial_quad_order), mp_dps=cfg.mp_dps, kernel_kwargs=kkw,
                    )
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    if not self._scalar_duffy_fallback_is_safe():
                        raise RuntimeError(
                            f"Batched DuffyRadial build failed for wrapped kernel {kname}; "
                            "scalar fallback is disabled because it may drop wrapper postprocessing"
                        ) from exc
                    if _duffy_fallback_is_disabled():
                        raise RuntimeError(
                            f"Batched DuffyRadial build failed for {kname} (dim={self.dim}) "
                            f"and the scalar fallback is refused because {DUFFY_NO_FALLBACK_ENV_VAR} is set: {reason}"
                        ) from exc
                    logger.warning("Batched DuffyRadial build failed for %s (%s); falling back to scalar", kname, type(exc).__name__, exc_info=exc)
                    warnings.warn(
                        f"Batched DuffyRadial table build failed for {kname} (dim={self.dim}); "
                        f"falling back to the scalar per-entry builder: {reason}. "
                        f"Set {DUFFY_NO_FALLBACK_ENV_VAR}=1 to make this an error.",
                        RuntimeWarning, stacklevel=2,
                    )
                    ret = _run_scalar("scalar-fallback", "Scalar fallback", reason=reason)
            else:
                ret = _run_scalar("scalar", "Scalar DuffyRadial build is not supported")

        if self.last_duffy_build_timings is not None:
            self.last_duffy_build_timings["normalizer_s"] = nmlz_s
            self.last_duffy_build_timings["total_with_normalizer_s"] = (
                self.last_duffy_build_timings["total_s"] + nmlz_s
            )
        if self.pb is not None:
            self.pb.finished()
        return ret

    def build_table(
        self, cl_ctx=None, queue=None, build_config=None, kernel_extra_kwargs=None, **kwargs
    ):
        """Fill in this table via the Duffy radial builder."""
        logger.info("[duffy] build_table invoked")
        self.build_table_via_duffy_radial(
            queue=queue, cl_ctx=cl_ctx, build_config=build_config,
            kernel_extra_kwargs=kernel_extra_kwargs, **kwargs,
        )

    def build_kernel_exterior_normalizer_table(
        self, cl_ctx=None, queue=None, *, config=None, **kwargs
    ):
        """Populate the exterior correction at this table's quadrature nodes."""
        del cl_ctx, queue, kwargs
        from volumential.kernels.free_space import FractionalLaplacianExterior

        order = getattr(self.integral_knl, "s", None)
        if config is None:
            if order is None:
                raise ValueError("provide FractionalLaplacianExterior(s) as config")
            config = FractionalLaplacianExterior(order)
        if not isinstance(config, FractionalLaplacianExterior):
            raise TypeError("config must be a FractionalLaplacianExterior")
        if order is not None and config.s != order:
            raise ValueError("fractional order differs from the table kernel")
        self.kernel_exterior_normalizers[:] = config.on_box(self.q_points, self.source_box_extent)

    # }}}


# }}}


# {{{ Table marshalling and device payload cache


def normalize_near_field_tables(target_kernels, near_field_table):
    """Normalize *near_field_table* into ``({repr(knl): [tables]}, n_tables)``."""
    if isinstance(near_field_table, list):
        assert len(target_kernels) == 1
        return {repr(target_kernels[0]): near_field_table}, len(near_field_table)
    if isinstance(near_field_table, NearFieldInteractionTable):
        assert len(target_kernels) == 1
        return {repr(target_kernels[0]): [near_field_table]}, 1
    if isinstance(near_field_table, dict):
        n_tables = {}
        for knl in target_kernels:
            kname = repr(knl)
            if kname not in near_field_table:
                raise RuntimeError(f"Missing nearfield table for {kname}.")
            if isinstance(near_field_table[kname], NearFieldInteractionTable):
                near_field_table[kname] = [near_field_table[kname]]
            else:
                assert isinstance(near_field_table[kname], list)
            n_tables[kname] = len(near_field_table[kname])
        return near_field_table, n_tables
    raise RuntimeError("Table type unrecognized.")


def validate_near_field_tables(
    target_kernels, near_field_table, n_tables, quad_order, tree
) -> tuple[float, int]:
    """Validate built near-field tables against *tree* and return ``(root_extent, start_level)``."""
    root_extent = near_field_table[repr(target_kernels[0])][0].source_box_extent
    starting_level = int(np.round(np.log2(tree.root_extent / root_extent)))
    multi_scalar = not isinstance(n_tables, dict) and n_tables > 1

    for knl in target_kernels:
        tables = near_field_table[repr(knl)]
        for lev, tbl in enumerate(tables):
            assert tbl.quad_order == quad_order
            if not tbl.is_built:
                raise RuntimeError("Near field interaction table needs to be built prior to being used")
            t_root = tbl.source_box_extent * (2**lev)
            assert abs(root_extent - t_root) < 1e-15
            if multi_scalar and abs(int(tree.root_extent / t_root) * t_root - tree.root_extent) >= 1e-15:
                raise RuntimeError(
                    "Incompatible list of tables: the source_box_extent of the root "
                    "table must divide the bounding box's extent by an integer."
                )
        if multi_scalar and not tree.nlevels <= len(tables) + starting_level:
            raise RuntimeError(
                f"Insufficient list of tables: the finest level mesh cells at level {tree.nlevels} are not covered."
            )
    return root_extent, starting_level


def _has_entries(table, entry_ids, *, chunk=ORBIT_BLOCK_WINDOW_ENTRIES) -> bool:
    """Whether *table* stores a finite value at every id of *entry_ids*."""
    ids = np.asarray(entry_ids)
    step = max(1, int(chunk))
    for start in range(0, max(1, ids.size), step):
        part = ids[start : start + step]
        ok = (
            bool(table.has_entry_data_for_full_indices(part))
            if hasattr(table, "has_entry_data_for_full_indices")
            else bool(np.all(np.isfinite(table.data[part])))
        )
        if not ok:
            return False
    return True


def _pack_level_tables(
    table_levels, layout_entry_ids, layout_entry_scales, table_value_dtype,
    *, chunk=ORBIT_BLOCK_WINDOW_ENTRIES,
):
    """Verify availability across levels and stack table values + normalizers."""
    n_layout = len(layout_entry_ids)
    step = max(1, int(chunk))
    windows = [(s, min(n_layout, s + step)) for s in range(0, n_layout, step)]
    if not any(np.any(layout_entry_ids[a:b] >= 0) for a, b in windows):
        raise RuntimeError("near-field reconstruction layout contains no entries")

    for lev, tbl in enumerate(table_levels):
        for a, b in windows:
            ids = layout_entry_ids[a:b]
            used = ids[ids >= 0]
            if used.size and not _has_entries(tbl, used, chunk=step):
                raise RuntimeError(
                    "near-field reconstruction layout references missing data"
                    if lev == 0
                    else "near-field levels disagree on reconstruction layout availability"
                )

    t0, n_lev = table_levels[0], len(table_levels)
    table_data = np.zeros((n_lev, n_layout), dtype=table_value_dtype)
    mode_nmlz = np.zeros((n_lev, len(t0.mode_normalizers)), dtype=t0.mode_normalizers.dtype)
    ext_nmlz = np.zeros(
        (n_lev, len(t0.kernel_exterior_normalizers)), dtype=t0.kernel_exterior_normalizers.dtype
    )
    for lev, tbl in enumerate(table_levels):
        for a, b in windows:
            ids = layout_entry_ids[a:b]
            mask = ids >= 0
            used = ids[mask]
            if not used.size:
                continue
            vals = (
                tbl.get_entry_data_for_full_indices(used)
                if hasattr(tbl, "get_entry_data_for_full_indices")
                else tbl.data[used]
            )
            table_data[lev, a:b][mask] = vals * np.asarray(
                layout_entry_scales[a:b][mask], dtype=table_value_dtype
            )
        mode_nmlz[lev] = tbl.mode_normalizers
        ext_nmlz[lev] = tbl.kernel_exterior_normalizers
    return table_data, mode_nmlz, ext_nmlz


def _table_data_fingerprint(arr, sample_bytes=4096) -> tuple:
    """Cheap content fingerprint of a table array, for cache keys."""
    narr = np.asarray(arr)
    nbytes = int(narr.nbytes)
    if nbytes == 0:
        return (str(narr.dtype), tuple(int(s) for s in narr.shape), 0, "")
    raw = narr.view(np.uint8).reshape(-1)
    sample = bytes(raw) if nbytes <= 2 * sample_bytes else bytes(raw[:sample_bytes]) + bytes(raw[-sample_bytes:])
    return (str(narr.dtype), tuple(int(s) for s in narr.shape), nbytes, hashlib.sha256(sample).hexdigest())


def _require_canonical_entries_across_levels(table_levels, kept_entry_ids):
    if len(kept_entry_ids) == 0:
        raise RuntimeError("near-field table contains no canonical entries")
    if not _has_entries(table_levels[0], kept_entry_ids):
        raise RuntimeError("near-field table is missing finite values for canonical entries")
    for tbl in table_levels[1:]:
        if not _has_entries(tbl, kept_entry_ids):
            raise RuntimeError("near-field levels disagree on canonical entry availability")


def _prepare_from_entry_map(table_levels, entry_map, table_value_dtype):
    """The List 1 payload of reduced tables whose symmetry has an orbit structure."""
    kept = entry_map.stored_ids
    _require_canonical_entries_across_levels(table_levels, kept)
    recon = _build_scalar_arithmetic_orbit_reconstruction(table_levels[0])
    if recon is None:
        recon = {"kind": "dense", "metadata_bytes": int(kept.nbytes), "entry_map": entry_map}
        layout_ids = np.asarray(kept, dtype=np.int64)
        layout_scales = np.ones(len(layout_ids), dtype=np.int8)
    else:
        layout_ids = np.asarray(recon["layout_entry_ids"], dtype=np.int64)
        layout_scales = np.asarray(recon["layout_entry_scales"])
    td, mn, en = _pack_level_tables(table_levels, layout_ids, layout_scales, table_value_dtype)
    return td, mn, en, np.empty(0, dtype=np.int32), np.empty(0, dtype=table_value_dtype), recon


def _prepare_table_data_and_entry_map(table_levels):
    """Combine per-level near-field tables into flat host arrays."""
    if not table_levels:
        raise ValueError("table_levels cannot be empty")
    t0 = table_levels[0]
    n_full = int(t0.n_cases * t0.n_pairs) if hasattr(t0, "n_cases") and hasattr(t0, "n_pairs") else len(t0.data)
    reduced = [bool(getattr(t, "table_data_is_symmetry_reduced", False)) for t in table_levels]
    if any(f != reduced[0] for f in reduced[1:]):
        raise RuntimeError("mixed full/reduced near-field table storage across levels")

    if hasattr(t0, "dtype"):
        val_dtype = np.dtype(t0.dtype)
    elif hasattr(t0, "get_reduced_table_data"):
        val_dtype = np.asarray(t0.get_reduced_table_data()[1]).dtype
    else:
        val_dtype = np.asarray(t0.data).dtype

    if reduced[0]:
        fast = _build_fast_scalar_arithmetic_orbit_reconstruction(t0)
        if fast is not None:
            td, mn, en = _pack_level_tables(
                table_levels,
                np.asarray(fast["layout_entry_ids"], dtype=np.int64),
                np.asarray(fast["layout_entry_scales"]),
                val_dtype,
            )
            return td, mn, en, np.empty(0, dtype=np.int32), np.empty(0, dtype=val_dtype), fast

        entry_map = reduced_entry_map(t0)
        if entry_map is not None:
            return _prepare_from_entry_map(table_levels, entry_map, val_dtype)

        table_entry_scales = np.ones(n_full, dtype=val_dtype)
        orbit_info = t0._get_orbit_canonical_info() if hasattr(t0, "_get_orbit_canonical_info") else None
        if orbit_info is not None and "canonical_entry_ids" in orbit_info:
            c_ids = np.asarray(orbit_info["canonical_entry_ids"], dtype=np.int64)
            kept = np.asarray(orbit_info["entry_ids"], dtype=np.int64)
            _require_canonical_entries_across_levels(table_levels, kept)
            compact = np.full(n_full, -1, dtype=np.int32)
            compact[kept] = np.arange(len(kept), dtype=np.int32)
            table_entry_ids = compact[c_ids]
            if "canonical_scales" in orbit_info:
                table_entry_scales = np.asarray(orbit_info["canonical_scales"], dtype=val_dtype)
        else:
            if hasattr(t0, "get_reduced_table_data"):
                kept = np.asarray(t0.get_reduced_table_data()[0], dtype=np.int64)
                fmask = None
            else:
                fmask = np.isfinite(t0.data)
                kept = np.flatnonzero(fmask).astype(np.int64)
            for tbl in table_levels[1:]:
                ok = (
                    np.array_equal(tbl.get_reduced_table_data()[0], kept)
                    if hasattr(tbl, "get_reduced_table_data")
                    else np.array_equal(np.isfinite(tbl.data), fmask)
                )
                if not ok:
                    raise RuntimeError("near-field levels disagree on symmetry-reduced entry ids")
            if len(kept) == 0:
                raise RuntimeError("near-field table contains no finite entries")
            table_entry_ids = np.full(n_full, -1, dtype=np.int32)
            table_entry_ids[kept] = np.arange(len(kept), dtype=np.int32)
    else:
        for tbl in table_levels:
            if not np.all(np.isfinite(tbl.data)):
                raise RuntimeError("full near-field table contains non-finite entries")
        kept = np.arange(n_full, dtype=np.int64)
        table_entry_ids = np.arange(n_full, dtype=np.int32)
        table_entry_scales = np.ones(n_full, dtype=val_dtype)

    recon = _build_scalar_arithmetic_orbit_reconstruction(t0, table_entry_ids, table_entry_scales)
    if recon is None:
        recon = {
            "kind": "dense",
            "metadata_bytes": int(table_entry_ids.nbytes + table_entry_scales.nbytes),
        }
    layout_ids = np.asarray(recon.get("layout_entry_ids", kept), dtype=np.int64)
    raw_scales = recon.get("layout_entry_scales")
    layout_scales = (
        np.ones(len(layout_ids), dtype=val_dtype)
        if raw_scales is None
        else np.asarray(raw_scales, dtype=val_dtype)
    )
    if layout_scales.shape != layout_ids.shape:
        raise RuntimeError("reconstruction layout entry scales have incompatible shape")
    td, mn, en = _pack_level_tables(table_levels, layout_ids, layout_scales, val_dtype)
    return td, mn, en, table_entry_ids, table_entry_scales, recon


def _normalize_table_list(
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
) -> list[NearFieldInteractionTable]:
    if isinstance(near_field_table, NearFieldInteractionTable):
        return [near_field_table]
    tables = list(near_field_table)
    if not tables:
        raise ValueError("near_field_table cannot be empty")
    for tbl in tables:
        if not isinstance(tbl, NearFieldInteractionTable):
            raise TypeError(
                f"near_field_table entries must be NearFieldInteractionTable instances, got {type(tbl).__name__}"
            )
    return tables


def _unpack_raw_orbit_matrices(tables: list[NearFieldInteractionTable], eval_dtype: np.dtype):
    """Unpack canonical-orbit matrices from *tables* into host arrays."""
    from volumential.tables.list1 import build_grouped_orbit_matrices

    t0 = tables[0]
    nums = {int(c) for vec in t0.interaction_case_vecs for c in vec}
    lo, hi = min(nums), max(nums)
    td, mn, en, eids, escales, recon = _prepare_table_data_and_entry_map(tables)
    td = td.astype(eval_dtype, copy=False)
    mn = mn.astype(eval_dtype, copy=False)
    en = en.astype(eval_dtype, copy=False)

    sym_maps = None
    if recon["kind"] == "dense":
        raw_sym = t0._get_online_symmetry_maps()
        mcs = raw_sym.get("mode_case_scale")
        mcs = (
            np.ones((t0.n_q_points, t0.n_cases), dtype=eval_dtype)
            if mcs is None
            else mcs.astype(eval_dtype, copy=False)
        )
        escales = escales.astype(eval_dtype, copy=False)
        sym_maps = {
            "mode_qpoint_map": np.asarray(raw_sym["mode_qpoint_map"], dtype=np.int32),
            "mode_case_map": np.asarray(raw_sym["mode_case_map"], dtype=np.int32),
            "mode_case_scale": np.asarray(mcs, dtype=eval_dtype),
        }

    return build_grouped_orbit_matrices(
        table0=t0, table_data_combined=td, mode_nmlz_combined=mn,
        exterior_mode_nmlz_combined=en, reconstruction_info=recon,
        table_entry_ids=eids, table_entry_scales=escales,
        symmetry_maps=sym_maps, base=hi - lo + 1, shift=-lo,
    )


def _extract_table_kernel_provenance(
    table: NearFieldInteractionTable,
) -> tuple[str | None, dict[str, complex]]:
    """Extract ``(kernel_family, param_dict)`` provenance from *table*."""
    family: str | None = None
    params: dict[str, complex] = {}
    raw_params = getattr(table, "_table_kernel_parameters", None)
    if isinstance(raw_params, Mapping):
        for k, v in raw_params.items():
            params[str(k)] = complex(v)
    kfunc = getattr(table, "kernel_func", None)
    if kfunc is not None and isinstance(getattr(kfunc, "_parameter_values", None), Mapping):
        for k, v in kfunc._parameter_values.items():
            params.setdefault(str(k), complex(v))

    sknl = getattr(table, "integral_knl", None)
    if sknl is None and kfunc is not None:
        sknl = getattr(kfunc, "_sumpy_knl", None)
    if sknl is not None:
        cname = type(sknl).__name__
        family = cname[:-6] if cname.endswith("Kernel") else cname

    if family is None:
        raw_tag = getattr(table, "_table_cache_request_kernel_type", None)
        if isinstance(raw_tag, str):
            family = {
                "laplace": "Laplace", "helmholtz": "Helmholtz",
                "yukawa": "Yukawa", "biharmonic": "Biharmonic", "stokeslet": "Stokeslet",
            }.get(raw_tag.strip().lower())
    return family, params


def fractional_cell_constant_table(dim, s, source_box_extent, *, integration_order=24):
    """Build the integral fractional-Laplacian table for cell-center constants."""
    from volumential.kernels.free_space import (
        FractionalLaplacianExterior,
        FractionalLaplacianKernel,
        fractional_laplacian_constant,
    )

    config = FractionalLaplacianExterior(s)
    if dim not in (1, 2, 3):
        raise ValueError("fractional cell tables require dimension 1, 2, or 3")
    if not np.isfinite(source_box_extent) or source_box_extent <= 0:
        raise ValueError("source box extent must be positive and finite")
    if not isinstance(integration_order, int) or integration_order < 2:
        raise ValueError("integration_order must be an integer of at least 2")

    constant = fractional_laplacian_constant(dim, s)
    power = -(dim + 2 * s) / 2
    kernel = FractionalLaplacianKernel(dim, s)
    table = NearFieldInteractionTable(
        1, dim=dim, sumpy_kernel=kernel, source_box_extent=source_box_extent,
        precomputed_q_points=np.full((1, dim), source_box_extent / 2.0), progress_bar=False,
    )
    nodes, weights = np.polynomial.legendre.leggauss(integration_order)
    coords = np.stack(np.meshgrid(*[(nodes + 1) / 2] * dim, indexing="ij"), axis=-1).reshape(-1, dim)
    qw = np.prod(np.meshgrid(*[weights / 2] * dim, indexing="ij"), axis=0).ravel()
    data = np.zeros(table.n_cases)
    pref = -constant * source_box_extent ** (-2 * s)
    for case, vec in enumerate(table.interaction_case_vecs):
        if any(vec):
            target = 0.5 + np.asarray(vec) / 4.0
            data[case] = pref * (qw @ (np.sum((target - coords) ** 2, axis=1) ** power))
    table.data = data
    table.mode_normalizers[:] = source_box_extent**dim
    table.build_kernel_exterior_normalizer_table(config=config)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    table.is_built = True
    return table


# }}}


# {{{ Covariant derivative & tensor canonical table sets


def _wrap_axis_derivative_kernel(
    base_kernel, component: tuple[int, ...], derivative_mode: str
):
    """Wrap *base_kernel* in ``AxisTargetDerivative`` or ``AxisSourceDerivative``."""
    from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative

    if derivative_mode == "target":
        wrapper = AxisTargetDerivative
    elif derivative_mode == "source":
        wrapper = AxisSourceDerivative
    else:
        raise ValueError(
            f"derivative_mode must be 'target' or 'source', got {derivative_mode!r}"
        )
    knl = base_kernel
    for axis in reversed(component):
        knl = wrapper(int(axis), knl)
    return knl


@dataclass(frozen=True)
class CovariantDerivativeTableSet:
    r"""Minimal :math:`B_d`-canonical table set for a derivative or tensor family.

    Stores only the :math:`S_d`-inequivalent canonical component tables
    (e.g., ``1`` table :math:`\partial_x G` for a 2D/3D gradient instead of
    :math:`d`, or ``2`` tables :math:`(\partial_{xx} G, \partial_{xy} G)` for
    a 2D/3D symmetric Hessian, Stokeslet, Navier--Cauchy elasticity, or Maxwell
    dyadic instead of ``6--9``) and reconstructs any component or case on
    demand via the closed-form 6-bit :math:`B_d` covariant action.
    """

    #: Covariant orbit specification for this derivative or tensor family.
    spec: CovariantDerivativeOrbitSpec
    #: Built canonical component tables keyed by canonical component tuple.
    canonical_tables: dict[tuple[int, ...], NearFieldInteractionTable]
    #: Component kernels used to build the canonical tables.
    component_kernels: dict[tuple[int, ...], object]
    #: Per-component and aggregate build timings and entry counts.
    build_timings: dict[str, object]

    @property
    def dim(self) -> int:
        """Spatial dimension (2 or 3)."""
        return int(self.spec.dim)

    @property
    def quad_order(self) -> int:
        """1D quadrature order per axis."""
        return int(next(iter(self.canonical_tables.values())).quad_order)

    @property
    def source_box_extent(self) -> float:
        """Source box side length of the canonical tables."""
        return float(next(iter(self.canonical_tables.values())).source_box_extent)

    def reconstruct_case(
        self,
        component: Sequence[int],
        case_id: int,
        *,
        out_dtype=None,
    ) -> np.ndarray:
        """Reconstruct the ``(n_q, n_q)`` matrix for *(component, case_id)*."""
        return reconstruct_derivative_case(
            self.canonical_tables,
            component,
            case_id,
            spec=self.spec,
            out_dtype=out_dtype,
        )

    def reconstruct_component_table(
        self,
        component: Sequence[int],
        *,
        sumpy_kernel=None,
        symmetry_reduced: bool = True,
    ) -> NearFieldInteractionTable:
        """Materialize a :class:`NearFieldInteractionTable` for *component* without quadrature.

        When ``symmetry_reduced=True`` (the default), evaluates only the
        requested component's orbit representatives directly from the canonical
        component table via covariant :math:`B_d` indexing—never forming a
        dense full-table array.
        """
        comp = tuple(int(a) for a in component)
        canon_comp, _ = self.spec.component_to_canonical(comp)
        src_tbl = self.canonical_tables[canon_comp]
        dim = int(src_tbl.dim)
        q = int(src_tbl.quad_order)
        n_q = int(src_tbl.n_q_points)
        n_pairs = int(src_tbl.n_pairs)
        dtype = np.dtype(src_tbl.dtype)

        if sumpy_kernel is None:
            sumpy_kernel = self.component_kernels.get(comp)
            if sumpy_kernel is None and self.spec.symmetric:
                sumpy_kernel = self.component_kernels.get(tuple(sorted(comp)))

        out_tbl = NearFieldInteractionTable(
            quad_order=q,
            dim=dim,
            dtype=dtype.type,
            sumpy_kernel=sumpy_kernel,
            kernel_type=src_tbl.kernel_type,
            derive_kernel_func=False,
            source_box_extent=float(src_tbl.source_box_extent),
            precomputed_q_points=src_tbl.q_points,
            _precomputed_gallery=(
                list(src_tbl.interaction_case_vecs),
                src_tbl.case_encode,
                src_tbl.case_indices.copy(),
            ),
            progress_bar=False,
        )
        out_tbl.mode_normalizers[:] = src_tbl.mode_normalizers
        out_tbl.kernel_exterior_normalizers[:] = src_tbl.kernel_exterior_normalizers
        if hasattr(src_tbl, "source_box_level"):
            out_tbl.source_box_level = src_tbl.source_box_level

        _, canon_cids, case_b_codes, case_cov_signs = self.spec.case_map_for_component(
            comp,
            src_tbl.interaction_case_vecs,
            src_tbl.case_encode,
            src_tbl.case_indices,
        )

        if symmetry_reduced and sumpy_kernel is not None:
            target_ids = np.asarray(out_tbl._get_invariant_entry_ids(), dtype=np.int64)
        else:
            target_ids = np.arange(int(src_tbl.n_cases) * n_pairs, dtype=np.int64)

        cids = target_ids // np.int64(n_pairs)
        rem = target_ids - cids * np.int64(n_pairs)
        s_idx = rem // np.int64(n_q)
        t_idx = rem - s_idx * np.int64(n_q)
        bc = case_b_codes[cids]
        cov_s = case_cov_signs[cids]
        s_canon = np.asarray(
            b_code_apply_node_index(bc, s_idx, q, dim), dtype=np.int64
        )
        t_canon = np.asarray(
            b_code_apply_node_index(bc, t_idx, q, dim), dtype=np.int64
        )
        src_full_ids = (
            canon_cids[cids].astype(np.int64) * np.int64(n_pairs)
            + s_canon * np.int64(n_q)
            + t_canon
        )

        if bool(getattr(src_tbl, "table_data_is_symmetry_reduced", False)):
            structure = src_tbl._get_orbit_structure()
            if structure is not None:
                rids, rvals = src_tbl.get_reduced_table_data()
                base_vals = unfold_reduced_entries(structure, rids, rvals, src_full_ids)
            else:
                info = src_tbl._get_orbit_canonical_info()
                mapped_ids = np.asarray(info["canonical_entry_ids"][src_full_ids], dtype=np.int64)
                mapped_scales = np.asarray(info["canonical_scales"][src_full_ids], dtype=dtype)
                base_vals = mapped_scales * np.asarray(
                    src_tbl.get_entry_data_for_full_indices(mapped_ids), dtype=dtype
                )
        else:
            base_vals = np.asarray(src_tbl.data[src_full_ids], dtype=dtype)

        vals = (cov_s.astype(dtype) * np.asarray(base_vals, dtype=dtype)).astype(
            dtype, copy=False
        )
        if symmetry_reduced and sumpy_kernel is not None:
            out_tbl.set_reduced_table_data(target_ids, vals)
        else:
            out_tbl.data = vals
        out_tbl.build_method = EXTERNAL_TABLE_BUILD_METHOD
        out_tbl.is_built = True
        return out_tbl

    def stored_bytes(self) -> int:
        """Total bytes stored across the canonical component tables in this set."""
        total = 0
        for tbl in self.canonical_tables.values():
            if bool(getattr(tbl, "table_data_is_symmetry_reduced", False)):
                rids, rvals = tbl.get_reduced_table_data()
                total += int(np.asarray(rvals).nbytes + np.asarray(rids).nbytes)
            else:
                total += int(np.asarray(tbl.data).nbytes)
        return total

    def estimated_unreduced_component_bytes(self, *, full_matrix: bool = False) -> int:
        """Estimated bytes if every component in the family were stored separately."""
        comps = self.spec.full_components if full_matrix else self.spec.components
        total = 0
        for comp in comps:
            canon_comp, _ = self.spec.component_to_canonical(comp)
            tbl = self.canonical_tables[canon_comp]
            if bool(getattr(tbl, "table_data_is_symmetry_reduced", False)):
                rids, rvals = tbl.get_reduced_table_data()
                total += int(np.asarray(rvals).nbytes + np.asarray(rids).nbytes)
            else:
                total += int(np.asarray(tbl.data).nbytes)
        return total


def build_covariant_derivative_table_set(
    base_kernel,
    quad_order: int,
    *,
    dim: int | None = None,
    order: int = 1,
    symmetric: bool = True,
    derivative_mode: str = "target",
    component_kernel_factory=None,
    source_box_extent: float = 1.0,
    dtype=np.float64,
    cl_ctx=None,
    queue=None,
    build_config: DuffyBuildConfig | None = None,
    kernel_extra_kwargs: Mapping | None = None,
    progress_bar: bool = False,
    **build_kwargs,
) -> CovariantDerivativeTableSet:
    r"""Build ONLY the minimal :math:`B_d`-canonical component tables for a derivative or tensor family.

    For a 3D gradient (``order=1``), builds only **1** canonical table
    (:math:`\partial_x G`) instead of 3 (**3x** less build time and VRAM). For
    a 3D symmetric second derivative or rank-2 Cartesian tensor (``order=2``,
    ``symmetric=True``; e.g., Hessian, Stokeslet, Navier--Cauchy elasticity, or
    Maxwell dyadic), builds only **2** canonical tables (``(0, 0)`` and
    ``(0, 1)``) instead of 6--9 (**3x--4.5x** less build time and VRAM).

    :arg base_kernel: Isotropic scalar :mod:`sumpy` kernel (may be ``None``
        when *component_kernel_factory* and *dim* are supplied).
    :arg quad_order: 1D Gauss--Legendre order per axis.
    :arg dim: Spatial dimension (2 or 3); inferred from *base_kernel* if omitted.
    :arg order: Derivative order / tensor rank (default ``1``).
    :arg symmetric: Whether tensor components are symmetric (default ``True``).
    :arg derivative_mode: ``"target"`` or ``"source"`` axis derivatives when
        *component_kernel_factory* is ``None``.
    :arg component_kernel_factory: Optional callable ``(component_tuple) -> kernel``
        returning the :mod:`sumpy` kernel for a component (e.g.,
        ``lambda ij: stokes_velocity(3, *ij)``).
    :returns: A :class:`CovariantDerivativeTableSet` holding the built canonical
        tables and timing/compression statistics.
    """
    eff_dim = int(getattr(base_kernel, "dim", 0) if dim is None else dim)
    spec = CovariantDerivativeOrbitSpec(dim=eff_dim, order=int(order), symmetric=bool(symmetric))
    if component_kernel_factory is None and base_kernel is None:
        raise ValueError("either base_kernel or component_kernel_factory must be provided")

    t_total0 = time.perf_counter()
    canonical_tables: dict[tuple[int, ...], NearFieldInteractionTable] = {}
    component_kernels: dict[tuple[int, ...], object] = {}
    per_comp_s: dict[tuple[int, ...], float] = {}
    per_comp_reps: dict[tuple[int, ...], int] = {}

    for comp in spec.canonical_components:
        knl = (
            component_kernel_factory(comp)
            if component_kernel_factory is not None
            else _wrap_axis_derivative_kernel(base_kernel, comp, derivative_mode)
        )
        component_kernels[comp] = knl
        tbl = NearFieldInteractionTable(
            quad_order=int(quad_order),
            dim=eff_dim,
            sumpy_kernel=knl,
            derive_kernel_func=False,
            source_box_extent=float(source_box_extent),
            dtype=dtype,
            progress_bar=progress_bar,
        )
        t0 = time.perf_counter()
        tbl.build_table(
            cl_ctx=cl_ctx,
            queue=queue,
            build_config=build_config,
            kernel_extra_kwargs=kernel_extra_kwargs,
            **build_kwargs,
        )
        per_comp_s[comp] = time.perf_counter() - t0
        per_comp_reps[comp] = int(len(tbl.get_reduced_entry_ids()))
        canonical_tables[comp] = tbl

    # Populate component_kernels metadata for all components so
    # reconstruct_component_table can construct symmetry-reduced tables cleanly.
    for comp in spec.full_components:
        if comp not in component_kernels:
            component_kernels[comp] = (
                component_kernel_factory(comp)
                if component_kernel_factory is not None
                else _wrap_axis_derivative_kernel(base_kernel, comp, derivative_mode)
            )

    timings: dict[str, object] = {
        "total_s": time.perf_counter() - t_total0,
        "per_canonical_component_s": per_comp_s,
        "per_canonical_component_reps": per_comp_reps,
        "n_canonical_components": len(spec.canonical_components),
        "n_total_components": len(spec.components),
        "n_full_components": len(spec.full_components),
        "compression_factor": spec.compression_factor(),
        "full_matrix_compression_factor": spec.compression_factor(full_matrix=True),
    }
    return CovariantDerivativeTableSet(
        spec=spec,
        canonical_tables=canonical_tables,
        component_kernels=component_kernels,
        build_timings=timings,
    )


# }}}
