# SPDX-License-Identifier: MIT
"""Near-field interaction table construction and hyperoctahedral orbit symmetry."""

import cmath
import logging
import numbers
import os
import time
import warnings
from dataclasses import dataclass, replace as dataclass_replace

import numpy as np

import loopy as lp
import pyopencl as cl
from pyopencl.tools import context_dependent_memoize
from pytools import memoize_method

import hashlib
from collections.abc import Mapping, Sequence
import volumential.tables.orbits as gallery
from volumential.tables.orbits import (
    _ARITHMETIC_RECONSTRUCTION_KINDS,
    _build_fast_scalar_arithmetic_orbit_reconstruction,
    _build_scalar_arithmetic_orbit_reconstruction,
)
import volumential.tables.duffy as squad
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d,
)
from volumential.tables.orbits import (
    build_arithmetic_case_metadata,
    enumerate_scalar_arithmetic_representatives,
)


logger = logging.getLogger("NearFieldInteractionTable")


_TABLE_BUILD_METHOD = "DuffyRadial"
_DUFFY_PROGRESS_STAGES = 3
_ARITHMETIC_INVARIANT_CACHE = {}
_ORBIT_CANONICAL_CACHE = {}
_FUSED_DUFFY_TUNIT_CACHE = {}

#: Environment variable that turns the batched-to-scalar DuffyRadial fallback
#: into a hard error.  Campaign runs set it so that a table which quietly
#: dropped to the (orders-of-magnitude slower, differently converged) scalar
#: per-entry builder cannot be mistaken for a batched build.  It is an
#: environment switch rather than a :class:`DuffyBuildConfig` field on purpose:
#: the build config is hashed into the table-cache fingerprint, so adding a
#: field there would invalidate every cached table and would make an
#: operational strictness policy part of the numerical cache key.
DUFFY_NO_FALLBACK_ENV_VAR = "VOLUMENTIAL_DUFFY_NO_FALLBACK"

#: Recognized values of ``table.build_routing``.
DUFFY_BUILD_ROUTINGS = (
    "batched",
    "scalar",
    "scalar-adaptive",
    "scalar-fallback",
)

#: Revision of the DuffyRadial builders.  Every build records it on the table
#: as ``table.builder_revision``, next to the routing, and the cache stores it
#: with the payload, so a cached table says which builder fixes it predates.
#: Bump it whenever a fix changes the values a builder produces, add the fix
#: to this list, and have the table manager's loader read the cached tables
#: the fix affects, and that record an older revision or none, as cache
#: misses:
#:
#: 1. The 2D scalar rule keeps complex values
#:    (`#180 <https://github.com/xywei/volumential/issues/180>`__). Before,
#:    it cast every integrand value to ``float``, so a complex 2D table built
#:    by the scalar builder held only the real part.
#: 2. The node set of the ``"tanh-sinh"`` radial rule is the whole
#:    :mod:`mpmath` tanh-sinh rule of its level, weighted by its step.
#:    Before, it was only the nodes that level adds to the one below, with
#:    weights that left out the step, so they summed to ``2**(level - 1)``
#:    (2048 at the default ``radial_quad_order`` of 61) instead of 1.  Every
#:    table built from that node set was wrong: a batched build in any
#:    dimension, and a scalar build in 1D or 3D.  The 2D scalar builder
#:    integrates ``"tanh-sinh"`` with ``mpmath.quadts`` and was right, and
#:    the default ``"tanh-sinh-fast"`` rule was never affected.
#:
#: A payload cached before revisions were recorded has none.
DUFFY_BUILDER_REVISION = 2


def _duffy_fallback_is_disabled():
    """Whether :data:`DUFFY_NO_FALLBACK_ENV_VAR` forbids the scalar fallback."""
    value = os.environ.get(DUFFY_NO_FALLBACK_ENV_VAR)
    if value is None:
        return False
    return value.strip().lower() not in ("", "0", "false", "no", "off")


# {{{ sumpy symbolic -> pymbolic

def _sumpy_symbolic_to_pymbolic(expr):
    """Convert *expr* from sumpy's active symbolic backend to :mod:`pymbolic`.

    ``sumpy.symbolic.SympyToPymbolicMapper`` used to follow whichever backend
    :mod:`sumpy` had selected: with symengine installed it derived from
    :mod:`pymbolic`'s ``SymEngineToPymbolicMapper``, so the one name covered
    both worlds.  `inducer/sumpy@d543b743
    <https://github.com/inducer/sumpy/commit/d543b743>`__ split the two apart
    and bound ``SympyToPymbolicMapper`` to :mod:`sympy` alone; handing it a
    symengine tree now raises ``NotImplementedError`` on the ``Pi`` and
    ``Complex`` nodes that every kernel scaling constant is made of.
    ``sumpy.symbolic.to_pymbolic`` is the backend-aware replacement, so use it
    when it exists and keep the old mapper for sumpy versions predating it.
    """
    import sumpy.symbolic as sumpy_sym

    to_pymbolic = getattr(sumpy_sym, "to_pymbolic", None)
    if to_pymbolic is not None:
        return to_pymbolic(expr)

    return sumpy_sym.SympyToPymbolicMapper()(expr)


def _symbolic_constant_as_number(expr):
    """*expr* as a Python number if it is symbol-free, otherwise *None*.

    A :class:`float` is returned when the imaginary part vanishes and a
    :class:`complex` otherwise, matching what the mappers produce for the
    same expression.  Everything that still mentions a symbol -- the
    ``mu``/``nu`` of the elasticity kernels, say -- is left for the mapper.
    """
    free_symbols = getattr(expr, "free_symbols", None)
    if free_symbols is None or free_symbols:
        return None

    try:
        value = complex(expr)
    except (ArithmeticError, AttributeError, RuntimeError, TypeError, ValueError):
        return None

    if not cmath.isfinite(value):
        return None

    if value.imag == 0.0:
        return value.real

    return value


def kernel_global_scaling_const_to_pymbolic(kernel):
    r"""*kernel*'s global scaling constant as a :mod:`pymbolic` expression.

    For every kernel Volumential tabulates the constant is a pure number --
    :math:`-1/(2\pi)`, :math:`1/(4\pi)`, :math:`i/4` -- so it is folded to a
    literal here.  That keeps the generated ``knl_scaling`` assignment a
    constant regardless of how the upstream mappers shape the expression tree.
    Kernels whose scaling still carries a symbol go through the backend-aware
    mapper unchanged.
    """
    expr = kernel.get_global_scaling_const()

    value = _symbolic_constant_as_number(expr)
    if isinstance(value, complex):
        return np.complex128(value)  # Loopy requires a sized complex literal.
    if value is not None:
        return value

    return _sumpy_symbolic_to_pymbolic(expr)

# }}}



def _kernel_symmetry_meta(kernel):
    """Return symmetry constraints/sign for table-entry orbit folding.

    Returns a tuple ``(constraint, sign_eval)``:
    - ``constraint(sign_tuple, perm_tuple) -> bool`` decides if a transform keeps
      this kernel within the same kernel type.
    - ``sign_eval(sign_tuple, perm_tuple) -> int`` returns +/-1 multiplier.
    """

    if kernel is None:
        return (lambda s, p: True), (lambda s, p: 1)

    cls_name = kernel.__class__.__name__

    from volumential.kernels.free_space import _Component

    if isinstance(kernel, _Component):
        axes = kernel.tensor_axes
        return (
            lambda signs, perm: all(perm[i] == i for i in axes),
            lambda signs, perm: int(np.prod([signs[i] for i in axes])),
        )

    if cls_name in {"AxisTargetDerivative", "AxisSourceDerivative"} and hasattr(
        kernel, "inner_kernel"
    ):
        axis = int(kernel.axis)
        inner_constraint, inner_sign = _kernel_symmetry_meta(kernel.inner_kernel)
        return (
            lambda s, p: p[axis] == axis and inner_constraint(s, p),
            lambda s, p: int(s[axis]) * int(inner_sign(s, p)),
        )

    if cls_name == "DirectionalSourceDerivative":
        source_direction = getattr(kernel, "_volumential_source_direction", None)
        dim = int(getattr(kernel.inner_kernel, "dim", 0) or 0)
        inner_constraint, inner_sign = _kernel_symmetry_meta(kernel.inner_kernel)

        if source_direction is None:
            # No direction metadata: stay conservative.
            def constraint(sign_tuple, perm_tuple):
                if dim > 0 and tuple(perm_tuple) != tuple(range(dim)):
                    return False
                return all(int(s) == 1 for s in sign_tuple)

            return constraint, (lambda s, p: 1)

        src_dir = np.asarray(source_direction, dtype=np.float64)
        if dim > 0 and src_dir.shape != (dim,):
            raise ValueError(
                "symmetry_source_direction has incompatible shape "
                f"{src_dir.shape}; expected ({dim},)"
            )

        def transformed_direction(sign_tuple, perm_tuple):
            vec = src_dir * np.asarray(sign_tuple, dtype=np.float64)
            vec = vec[np.asarray(perm_tuple, dtype=np.int32)]
            return vec

        def constraint(sign_tuple, perm_tuple):
            vec = transformed_direction(sign_tuple, perm_tuple)
            return bool(
                (np.allclose(vec, src_dir) or np.allclose(vec, -src_dir))
                and inner_constraint(sign_tuple, perm_tuple)
            )

        def sign_eval(sign_tuple, perm_tuple):
            vec = transformed_direction(sign_tuple, perm_tuple)
            if np.allclose(vec, src_dir):
                return int(inner_sign(sign_tuple, perm_tuple))
            if np.allclose(vec, -src_dir):
                return int(-inner_sign(sign_tuple, perm_tuple))
            raise RuntimeError(
                "unexpected non-collinear directional symmetry transform"
            )

        return constraint, sign_eval

    if hasattr(kernel, "inner_kernel"):
        return _kernel_symmetry_meta(kernel.inner_kernel)

    # Sumpy Cartesian tensor component kernels (Stokeslet, Elasticity,
    # Brinkmanlet, Stresslet, BrinkmanStress) carry icomp/jcomp/(kcomp).
    if hasattr(kernel, "icomp") and hasattr(kernel, "jcomp"):
        axes = tuple(
            int(getattr(kernel, attr))
            for attr in ("icomp", "jcomp", "kcomp")
            if hasattr(kernel, attr)
        )
        return (
            lambda signs, perm, _axes=axes: all(perm[i] == i for i in _axes),
            lambda signs, perm, _axes=axes: int(np.prod([signs[i] for i in _axes])),
        )

    return (lambda s, p: True), (lambda s, p: 1)


def _kernel_requires_identity_online_symmetry_maps(kernel):
    """Return whether online source-mode symmetry maps must be identity.

    The online maps in :meth:`NearFieldInteractionTable._get_online_symmetry_maps`
    assume the full sign/permutation group acts without kernel-side constraints
    and with unit sign. This holds for scalar Laplace/Yukawa kernels, but not for
    derivative wrappers (axis/directional source or target derivatives).

    For constrained/sign-changing kernels, applying those generic maps can route
    (source_mode, target_point, case) to non-equivalent entries and break basic
    physical symmetries (e.g. odd/even parity). In that case, keep runtime maps
    as identity and rely on the precomputed entry-id/sign maps instead.
    """

    if kernel is None:
        return False

    dim = int(getattr(kernel, "dim", 0) or 0)
    if dim <= 0:
        return False

    from itertools import permutations, product

    constraint, sign_eval = _kernel_symmetry_meta(kernel)
    for sign_tuple in product([-1, 1], repeat=dim):
        for perm_tuple in permutations(range(dim)):
            if not constraint(sign_tuple, perm_tuple):
                return True
            if int(sign_eval(sign_tuple, perm_tuple)) != 1:
                return True

    return False


def _require_integrable_duffy_kernel(kernel):
    """Reject hypersingular mixed self entries before ordinary Duffy quadrature."""
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel, YukawaKernel

    wrappers = set()
    while hasattr(kernel, "inner_kernel"):
        wrappers.add(type(kernel).__name__)
        kernel = kernel.inner_kernel
    if (isinstance(kernel, (LaplaceKernel, HelmholtzKernel, YukawaKernel))
            and wrappers.intersection({"AxisSourceDerivative", "DirectionalSourceDerivative"})
            and wrappers.intersection({"AxisTargetDerivative", "DirectionalTargetDerivative"})):
        raise ValueError(
            "mixed source/target derivatives require a distributional finite-part "
            "self entry; register an externally regularized table with register_external_table"
        )


def _kernel_uses_target_minus_source_displacement(kernel):
    """Return whether kernel evaluation should use (target - source).

    Sumpy translation-invariant kernels are expressed in terms of the displacement
    vector from source to target. Feeding (source - target) is equivalent for even
    scalar kernels, but flips odd derivatives. Use (target - source) for all
    sumpy-like kernels so scalar/derivative signs stay consistent across table,
    P2P, and far-field evaluation paths.
    """

    if kernel is None:
        return False

    return hasattr(kernel, "get_expression") and hasattr(
        kernel, "get_global_scaling_const"
    )


@dataclass(frozen=True)
class DuffyBuildConfig:
    """Quadrature settings for one Duffy near-field table build.

    The single object that carries a build's accuracy knobs from the caller to
    :meth:`NearFieldInteractionTable.build_table_via_duffy_radial`: the radial
    rule and its order, the regular (angular/tensor) order, and the mpmath
    working precision. It is frozen, so it can be recorded verbatim in a
    table's provenance.
    """

    radial_rule: str = "tanh-sinh-fast"
    regular_quad_order: object = 20
    radial_quad_order: object = 61
    mp_dps: int = 50


@dataclass(frozen=True)
class SymmetryReductionDiagnostics:
    """What a table's symmetry reduction bought, and what it cost.

    Reported by
    :meth:`NearFieldInteractionTable.get_symmetry_reduction_diagnostics`: the
    entry counts before and after reduction and their ratio, the orbit-size
    histogram and sign bookkeeping behind it, the payload sizes of the three
    representations, and the error of reconstructing the full table from the
    representatives.

    The two error fields are ``None`` unless there is finite reference data to
    reconstruct against.  A table that has not been reduced yet supplies its
    own :attr:`~NearFieldInteractionTable.data` for that, so the usual dense
    call fills them in; an already reduced table has no full array to compare
    with, and there the caller has to pass ``reference_data``.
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


# }}} End kernel function getters


def _real_points(points, dtype):
    """*points*, positions, as a real array of *dtype*.

    Positions are real whatever the value dtype of a table.  A complex table
    used to keep precomputed quadrature points in its own complex dtype, so a
    cache it wrote may hold them as complex: that is accepted when the
    imaginary part is exactly zero, which makes dropping it exact, and refused
    otherwise.
    """
    points = np.asarray(points)
    if np.iscomplexobj(points):
        if np.any(points.imag):
            raise ValueError("quadrature points must be real")
        points = points.real
    return np.asarray(points, dtype=dtype)


def _is_sumpy_kernel_like(sknl):
    return hasattr(sknl, "get_expression") and hasattr(sknl, "get_global_scaling_const")


def _sumpy_kernel_dim(sknl, fallback_dim=None):
    for attr_name in ("dim", "ambient_dim"):
        dim = getattr(sknl, attr_name, None)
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

    The table builders evaluate the kernel at quadrature nodes as an ordinary
    Python function, so the kernel's symbolic expression -- source and target
    post-processing applied, multiplied by its global scaling constant -- is
    lambdified, with the Hankel and modified-Bessel calls routed to
    :mod:`scipy.special`.  *parameter_values* substitutes the kernel's free
    symbols, such as a wave number, before lambdification; *fallback_dim*
    supplies the dimension for a kernel object that carries neither ``dim``
    nor ``ambient_dim``.
    """
    if not _is_sumpy_kernel_like(sknl):
        raise TypeError(
            "sumpy_kernel_to_lambda requires a sumpy-like kernel object with "
            "get_expression and get_global_scaling_const methods"
        )

    from sympy import Matrix, Symbol, lambdify, symbols

    import scipy.special as sp

    def _hankel1(order, arg, nderivs=0):
        return sp.h1vp(order, arg, n=nderivs)

    def _besselk(order, arg, nderivs=0):
        return sp.kvp(order, arg, n=nderivs)

    dim = _sumpy_kernel_dim(sknl, fallback_dim=fallback_dim)
    var_name_prefix = "x"
    var_names = " ".join([var_name_prefix + str(i) for i in range(dim)])
    arg_names = symbols(var_names)
    args = [Symbol(var_name_prefix + str(i)) for i in range(dim)]
    arg_vec = Matrix(args)

    expr = (
        sknl.postprocess_at_target(
            sknl.postprocess_at_source(sknl.get_expression(args), arg_vec),
            arg_vec,
        )
        * sknl.get_global_scaling_const()
    )
    if parameter_values:
        subs_map = {}
        for name, value in parameter_values.items():
            name_str = str(name)
            subs_map[Symbol(name_str)] = value
            subs_map[Symbol(f"_spatial_constant_{name_str}")] = value
        expr = expr.subs(subs_map)

    lmd = lambdify(
        arg_names,
        expr,
        modules=[
            {
                "hankel_1": _hankel1,
                "Hankel1": _hankel1,
                "besselk": _besselk,
            },
            "scipy",
            "numpy",
        ],
    )

    def func(x, y=None, z=None):
        coord = (x, y, z)
        return lmd(*coord[:dim])

    return func


@context_dependent_memoize
def _memoized_fused_duffy_table_executor(context, program):
    return program.executor(context)


def _get_fused_duffy_table_executor(context, program):
    """Return the executor of a fused Duffy table *program* for *context*.

    The program is memoized per table and node count, and the executor holds
    its compiled code, so later builds with the same program, whatever their
    entry count, compile nothing. A program that cannot be hashed gets a new
    executor, as before.
    """
    try:
        hash(program)
    except TypeError:
        return program.executor(context)
    return _memoized_fused_duffy_table_executor(context, program)


# {{{ table data structure


class NearFieldInteractionTable:
    """Class for a near-field interaction table.

    A near-field interaction table stores precomputed singular integrals
    on template boxes and supports transforms to actual boxes on lookup.
    The query process is done through scaling the entries based on actual
    box sized.

    Orientations are ordered counter-clockwise.

    A template box is one of [0,1]^dim
    """

    # {{{ constructor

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
        """
        kernel_type determines how the kernel is scaled w.r.t. box size.
        The table build method is DuffyRadial.

        The source box is [0, source_box_extent]^dim
        """
        self.quad_order = quad_order
        self.dim = dim
        self.dtype = np.dtype(dtype).type

        assert source_box_extent > 0
        self.source_box_extent = source_box_extent

        self.center = np.ones(self.dim) * 0.5 * self.source_box_extent

        if build_method is None:
            build_method = _TABLE_BUILD_METHOD
        if build_method != _TABLE_BUILD_METHOD:
            raise NotImplementedError(
                f"Unsupported build_method={build_method!r}; use {_TABLE_BUILD_METHOD}."
            )

        self.build_method = _TABLE_BUILD_METHOD
        self._auto_build_queue = None
        self._orbit_info_cache = {}
        symmetry_source_direction = kwargs.pop("symmetry_source_direction", None)
        if symmetry_source_direction is None:
            self.symmetry_source_direction = None
        else:
            self.symmetry_source_direction = np.asarray(
                symmetry_source_direction, dtype=np.float64
            )

        if kernel_func is None and sumpy_kernel is not None and derive_kernel_func:
            if _is_sumpy_kernel_like(sumpy_kernel):
                kernel_func = sumpy_kernel_to_lambda(sumpy_kernel, fallback_dim=dim)
            else:
                raise TypeError(
                    "Unsupported sumpy_kernel object. Provide a sumpy-like kernel "
                    "with get_expression/get_global_scaling_const, pass kernel_func "
                    "explicitly, or set derive_kernel_func=False."
                )

        if dim not in (1, 2, 3):
            raise NotImplementedError
        self.kernel_func = kernel_func
        self.kernel_type = kernel_type
        self.integral_knl = sumpy_kernel

        # number of quad points per box
        # equals to the number of modes per box
        self.n_q_points = self.quad_order**dim

        # Normalizers for polynomial modes
        # Needed only when we want to rescale log type kernels
        self.mode_normalizers = np.zeros(self.n_q_points, dtype=self.dtype)

        # Exterior normalizers for hypersingular kernels
        self.kernel_exterior_normalizers = np.zeros(self.n_q_points, dtype=self.dtype)

        # number of (source_mode, target_point) pairs between two boxes
        self.n_pairs = self.n_q_points**2

        # possible interaction cases
        self.interaction_case_vecs, self.case_encode, self.case_indices = (
            gallery.generate_list1_gallery(self.dim)
        )
        self.n_cases = len(self.interaction_case_vecs)

        precomputed_q_points = kwargs.pop("precomputed_q_points", None)

        if precomputed_q_points is not None:
            # positions: real, whatever the value dtype
            q_points = _real_points(precomputed_q_points, self._get_geom_dtype())
            expected_shape = (self.n_q_points, self.dim)
            if q_points.shape != expected_shape:
                raise ValueError(
                    "precomputed_q_points has shape "
                    f"{q_points.shape}, expected {expected_shape}"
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

        if self.dim == 2:
            total_evals = self.n_q_points + _DUFFY_PROGRESS_STAGES
        else:
            total_evals = _DUFFY_PROGRESS_STAGES

        if progress_bar:
            from pytools import ProgressBar

            self.pb = ProgressBar("Building table:", total_evals)
        else:
            self.pb = None

        self.is_built = False
        self.last_duffy_order_selection = None
        self.last_duffy_build_timings = None
        self.table_data_is_symmetry_reduced = False

        # Which DuffyRadial builder actually produced this table's data (one
        # of DUFFY_BUILD_ROUTINGS), when the batched builder failed and the
        # scalar builder took over, why, and the DUFFY_BUILDER_REVISION of
        # the builder.  All three are persisted with the table payload so a
        # cached table remembers how it was built.
        self.build_routing = None
        self.build_fallback_reason = None
        self.builder_revision = None

    # }}} End constructor

    @property
    def data(self):
        """The table entries, allocated full of NaN on first access.

        Assigning to it drops the orbit representative ids and marks the table
        as no longer symmetry-reduced, so the value is taken as the *full*
        entry array from then on.  The setter only coerces the dtype; giving it
        anything but a one-dimensional array of ``_full_entry_count()`` values
        is a caller error that later entry lookups will discover, not something
        it rejects.
        """
        if self._data is None:
            self._data = np.empty(self._full_entry_count(), dtype=self.dtype)
            self._data.fill(np.nan)
        return self._data

    @data.setter
    def data(self, value):
        """Replace table entries with a dense array, disabling reduced storage."""
        self._data = np.asarray(value, dtype=self.dtype)
        self.reduced_entry_ids = None
        self.table_data_is_symmetry_reduced = False

    def _get_geom_dtype(self):
        value_dtype = np.dtype(self.dtype)
        if np.issubdtype(value_dtype, np.complexfloating):
            return np.float64
        return value_dtype.type

    def _get_batched_accumulation_dtype(self):
        value_dtype = np.dtype(self.dtype)
        if np.issubdtype(value_dtype, np.complexfloating):
            return value_dtype.type

        if self.integral_knl is None:
            return value_dtype.type

        if bool(getattr(self.integral_knl, "is_complex_valued", False)):
            return np.complex128

        return value_dtype.type

    # {{{ encode to table index

    def get_entry_index(self, source_mode_index, target_point_index, case_id):
        """Full table entry id of one (source mode, target, case) interaction.

        On a symmetry-reduced table this is the id of the entry's orbit
        representative, so an interaction and its images under the kernel's
        symmetries resolve to one id. To read the physical interaction with
        its reflection sign, pass the unreduced
        ``case_id * n_pairs + source_mode_index * n_q_points + target_point_index``
        to :meth:`get_entry_data`.  :meth:`decode_index` inverts the
        unreduced form of the same encoding.

        The id addresses the *full* entry space, which is an index into
        :attr:`data` only while the table is stored densely.  Compact reduced
        storage (:meth:`set_reduced_table_data`) keeps the values in a shorter
        array addressed through ``reduced_entry_ids``, so read a value with
        :meth:`get_entry_data` or :meth:`get_entry_data_for_full_indices`
        rather than by indexing :attr:`data` with what this returns.
        """
        assert source_mode_index >= 0 and source_mode_index < self.n_q_points
        assert target_point_index >= 0 and target_point_index < self.n_q_points
        pair_id = source_mode_index * self.n_q_points + target_point_index

        if self.table_data_is_symmetry_reduced:
            full_entry_id = case_id * self.n_pairs + pair_id
            orbit_info = self._get_orbit_canonical_info()
            return int(orbit_info["canonical_entry_ids"][full_entry_id])

        return int(case_id * self.n_pairs + pair_id)

    # }}} End encode to table index

    # {{{ decode table index to entry info

    def decode_index(self, entry_id):
        """This is the inverse function of get_entry_index()"""

        index_info = {}

        case_id = entry_id // self.n_pairs
        pair_id = entry_id % self.n_pairs

        source_mode_index = pair_id // self.n_q_points
        target_point_index = pair_id % self.n_q_points

        index_info["case_index"] = case_id
        index_info["source_mode_index"] = source_mode_index
        index_info["target_point_index"] = target_point_index

        return index_info

    # }}} End decode table index to entry info

    # {{{ basis modes in the template box

    def unwrap_mode_index(self, mode_index):
        """Split a flat row-major basis-mode index into one index per axis."""
        return self._get_all_mode_axes()[int(mode_index)].tolist()

    def _build_mode_callable(self, mode_index, *, template):
        assert 0 <= mode_index < self.n_q_points
        idx = self.unwrap_mode_index(mode_index)
        dim = self.dim
        dtype = self.dtype

        if self.quad_order == 1:
            def mode(*coords):
                assert len(coords) == dim
                bcoords = np.broadcast_arrays(*(np.asarray(c) for c in coords))
                fvals = np.ones(bcoords[0].shape, dtype=dtype)
                return fvals.item() if all(c.ndim == 0 for c in bcoords) and fvals.size == 1 else fvals
            return mode

        xi = np.array([p[dim - 1] for p in self.q_points[: self.quad_order]])
        if template:
            xi = xi / self.source_box_extent
        bary_w = barycentric_lagrange_weights(xi)
        extent = self.source_box_extent

        def _remap(coord):
            c = np.asarray(coord)
            return c if template else np.where((c < 0) | (c > extent), 0.5 * (c + extent), c)

        def mode(*coords):
            assert len(coords) == dim
            is_scalar = all(np.asarray(c).ndim == 0 for c in coords)
            fvals = np.ones(_remap(coords[0]).shape, dtype=dtype)
            for d, coord in enumerate(coords):
                fvals = np.multiply(
                    fvals, evaluate_lagrange_basis_1d(xi, idx[d], _remap(coord), weights=bary_w)
                )
            return fvals.item() if is_scalar and fvals.size == 1 else fvals

        return mode

    def get_template_mode(self, mode_index):
        """The *mode_index*-th basis mode of the template box, as a callable.

        Template modes are defined on an l_infty circle.
        """
        return self._build_mode_callable(mode_index, template=True)

    def get_mode(self, mode_index):
        """Return the *mode_index*-th basis mode defined on the source box."""
        return self._build_mode_callable(mode_index, template=False)

    # }}} End basis modes in the template box

    # {{{ build table via transform

    def find_target_point(self, target_point_index, case_index):
        """Return the target point coordinates in the source-box frame."""
        assert 0 <= target_point_index < self.n_q_points
        return self._get_case_target_points()[:, int(case_index), int(target_point_index)].copy()

    def get_entry_data(self, entry_id):
        """Return the requested entry value from full or orbit-reduced storage."""
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                raise RuntimeError("table data has not been built")
            return self._data[entry_id]

        orbit_info = self._get_orbit_canonical_info()
        canonical_entry_ids = orbit_info["canonical_entry_ids"]
        canonical_scales = orbit_info["canonical_scales"]
        canonical_entry_id = int(canonical_entry_ids[entry_id])
        canonical_value = self.get_entry_data_for_full_indices([canonical_entry_id])[0]

        return self.dtype(canonical_scales[entry_id]) * canonical_value

    def _full_entry_count(self):
        return int(self.n_cases * self.n_pairs)

    def _uses_dense_entry_indexing(self):
        return self._data is not None and int(len(self._data)) == self._full_entry_count()

    def get_reduced_entry_ids(self):
        """Return full entry IDs stored by the current reduced representation."""

        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                return np.empty(0, dtype=np.int64)
            return np.arange(len(self._data), dtype=np.int64)

        if self.reduced_entry_ids is not None:
            return np.asarray(self.reduced_entry_ids, dtype=np.int64)

        if self._uses_dense_entry_indexing():
            return np.flatnonzero(np.isfinite(self._data)).astype(np.int64)

        raise RuntimeError("compact reduced table is missing reduced_entry_ids")

    def get_reduced_table_data(self):
        """Return ``(full_entry_ids, values)`` for stored table entries."""

        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                return (
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=self.dtype),
                )
            data = np.asarray(self._data)
            return np.arange(len(data), dtype=np.int64), data

        entry_ids = self.get_reduced_entry_ids()
        if not self._uses_dense_entry_indexing():
            return entry_ids, np.asarray(self._data)
        return entry_ids, np.asarray(self._data)[entry_ids]

    def set_reduced_table_data(self, entry_ids, values):
        """Store reduced table values compactly by full entry ID."""

        entry_ids = np.asarray(entry_ids, dtype=np.int64)
        values = np.asarray(values, dtype=self.dtype)
        if entry_ids.ndim != 1 or values.ndim != 1:
            raise ValueError("entry_ids and values must be one-dimensional")
        if entry_ids.shape != values.shape:
            raise ValueError(
                "entry_ids and values must have the same shape for reduced storage"
            )
        if entry_ids.size and not np.all(entry_ids[:-1] <= entry_ids[1:]):
            order = np.argsort(entry_ids, kind="stable")
            entry_ids = entry_ids[order]
            values = values[order]
        if entry_ids.size:
            if entry_ids[0] < 0 or entry_ids[-1] >= self._full_entry_count():
                raise ValueError("entry_ids must be valid full table entry IDs")
            if np.any(entry_ids[:-1] == entry_ids[1:]):
                raise ValueError("entry_ids must be unique")
        entry_ids = np.ascontiguousarray(entry_ids, dtype=np.int64)
        values = np.ascontiguousarray(values, dtype=self.dtype)
        self.reduced_entry_ids = entry_ids
        self._data = values
        self.table_data_is_symmetry_reduced = True

    def get_entry_data_for_full_indices(self, entry_ids):
        """Return stored values addressed by full table entry IDs."""

        entry_ids = np.asarray(entry_ids, dtype=np.int64)
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                raise RuntimeError("table data has not been built")
            return np.asarray(self._data)[entry_ids]

        if self._uses_dense_entry_indexing():
            values = np.asarray(self._data)[entry_ids]
            if not np.all(np.isfinite(values)):
                raise RuntimeError(
                    "missing canonical table entry data for orbit-reduced table"
                )
            return values

        stored_entry_ids = self.get_reduced_entry_ids()
        positions = np.searchsorted(stored_entry_ids, entry_ids)
        if np.any(positions >= len(stored_entry_ids)) or not np.array_equal(
            stored_entry_ids[positions], entry_ids
        ):
            raise RuntimeError(
                "missing canonical table entry data for compact orbit-reduced table"
            )
        return np.asarray(self._data)[positions]

    def has_entry_data_for_full_indices(self, entry_ids):
        """Return whether all full entry IDs have stored finite values."""

        entry_ids = np.asarray(entry_ids, dtype=np.int64)
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                return False
            return bool(np.all(np.isfinite(np.asarray(self._data)[entry_ids])))
        try:
            values = self.get_entry_data_for_full_indices(entry_ids)
        except RuntimeError:
            return False
        return bool(np.all(np.isfinite(values)))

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
                raise ValueError(
                    "scalar DuffyRadial quadrature requires kernel_func or sumpy_kernel"
                )
            try:
                self.kernel_func = sumpy_kernel_to_lambda(self.integral_knl)
            except Exception as exc:
                raise RuntimeError(
                    "failed to derive kernel_func from sumpy_kernel for scalar "
                    "DuffyRadial quadrature"
                ) from exc

        kernel_func = self.kernel_func
        entry_info = self.decode_index(entry_id)
        source_mode = self.get_mode(entry_info["source_mode_index"])
        target_point = self.find_target_point(
            target_point_index=entry_info["target_point_index"],
            case_index=entry_info["case_index"],
        )
        t_minus_s = _kernel_uses_target_minus_source_displacement(self.integral_knl)

        def integrand(*coords):
            shifted = (
                [target_point[i] - coords[i] for i in range(self.dim)]
                if t_minus_s
                else [coords[i] - target_point[i] for i in range(self.dim)]
            )
            return source_mode(*coords) * kernel_func(*shifted)

        if self.dim == 2:
            integral, _ = squad.box_quad_duffy_radial(
                func=integrand, a=0, b=self.source_box_extent, c=0, d=self.source_box_extent,
                singular_point=target_point, args=(), radial_rule=radial_rule,
                deg_theta=deg_theta, radial_quad_order=radial_quad_order, mp_dps=mp_dps,
            )
        else:
            integral, _ = squad.box_quad_duffy_radial_nd(
                func=integrand, bounds=[(0.0, self.source_box_extent)] * self.dim,
                singular_point=target_point, args=(), radial_rule=radial_rule,
                deg_regular=deg_theta, radial_quad_order=radial_quad_order, mp_dps=mp_dps,
            )
        return (entry_id, integral)

    def _get_barycentric_data(self):
        geom_dtype = self._get_geom_dtype()
        xi = np.asarray(
            [p[self.dim - 1] for p in self.q_points[: self.quad_order]],
            dtype=geom_dtype,
        )
        return xi, barycentric_lagrange_weights(xi).astype(geom_dtype)

    def _orbit_cache_key(self):
        return (
            int(self.dim),
            int(self.quad_order),
            tuple(tuple(int(c) for c in vec) for vec in self.interaction_case_vecs),
            repr(self.integral_knl),
            None
            if self.symmetry_source_direction is None
            else tuple(
                np.asarray(self.symmetry_source_direction, dtype=float).tolist()
            ),
        )

    def _get_scalar_arithmetic_invariant_entry_info(self):
        if self.dim not in (2, 3):
            return None
        if _kernel_requires_identity_online_symmetry_maps(self.integral_knl):
            return None

        cache_key = ("scalar-arithmetic", self._orbit_cache_key())
        cached = self._orbit_info_cache.get(cache_key)
        if cached is not None:
            return cached

        cached = _ARITHMETIC_INVARIANT_CACHE.get(cache_key)
        if cached is not None:
            self._orbit_info_cache[cache_key] = cached
            return cached

        metadata = build_arithmetic_case_metadata(self)
        if metadata is None:
            return None

        entry_ids = enumerate_scalar_arithmetic_representatives(self, metadata)
        n_q_points_i64 = np.int64(self.n_q_points)
        n_pairs_i64 = np.int64(self.n_pairs)

        source_mode_indices = (
            (entry_ids % n_pairs_i64) // n_q_points_i64
        ).astype(np.int32)
        target_point_indices = (entry_ids % n_q_points_i64).astype(np.int32)
        case_indices = (entry_ids // n_pairs_i64).astype(np.int32)
        mode_axes = np.ascontiguousarray(
            self._get_all_mode_axes()[source_mode_indices], dtype=np.int32
        )

        metadata_payload = {
            key: value
            for key, value in metadata.items()
            if key not in {"case_value_offsets_i64"}
        }
        result = {
            "kind": "scalar-arithmetic-orbit",
            "entry_ids": np.ascontiguousarray(entry_ids, dtype=np.int64),
            "case_indices": case_indices,
            "target_point_indices": target_point_indices,
            "source_mode_indices": source_mode_indices,
            "mode_axes": mode_axes,
            "arithmetic_metadata": metadata_payload,
        }
        _ARITHMETIC_INVARIANT_CACHE[cache_key] = result
        self._orbit_info_cache[cache_key] = result
        return result

    def _get_invariant_entry_info(self):
        fast_info = self._get_scalar_arithmetic_invariant_entry_info()
        if fast_info is not None:
            return fast_info
        return self._get_orbit_canonical_info()

    def reconstruct_full_table_from_symmetry(self, canonical_data=None):
        """Reconstruct full table data from orbit-canonical representatives."""
        orbit_info = self._get_orbit_canonical_info()
        entry_ids = np.asarray(orbit_info["entry_ids"], dtype=np.int64)
        canonical_entry_ids = np.asarray(orbit_info["canonical_entry_ids"], dtype=np.int64)
        canonical_scales = np.asarray(orbit_info["canonical_scales"], dtype=self.dtype)

        if canonical_data is None:
            representative_values = self.get_entry_data_for_full_indices(entry_ids)
        else:
            canonical_data = np.asarray(canonical_data, dtype=self.dtype)
            if canonical_data.shape[0] == self._full_entry_count():
                representative_values = canonical_data[entry_ids]
            elif canonical_data.shape[0] == len(entry_ids):
                representative_values = canonical_data
            else:
                raise ValueError(
                    "canonical_data must be indexed by full table entry ids or "
                    "by orbit representatives; "
                    f"expected length {self._full_entry_count()} or "
                    f"{len(entry_ids)}, got {canonical_data.shape[0]}"
                )

        representative_positions = np.searchsorted(entry_ids, canonical_entry_ids)
        if np.any(representative_positions >= len(entry_ids)) or not np.array_equal(
            entry_ids[representative_positions], canonical_entry_ids
        ):
            raise RuntimeError("orbit canonical IDs are not present in representatives")
        return canonical_scales * representative_values[representative_positions]

    def get_symmetry_reduction_diagnostics(self, reference_data=None):
        """Return paper-facing symmetry-reduction counts and reconstruction errors."""
        orbit_info = self._get_orbit_canonical_info()
        entry_ids = np.asarray(orbit_info["entry_ids"], dtype=np.int64)
        canonical_entry_ids = np.asarray(orbit_info["canonical_entry_ids"], dtype=np.int64)
        canonical_scales = np.asarray(orbit_info["canonical_scales"], dtype=self.dtype)
        canonical_scale_signs = np.real(canonical_scales).astype(np.float64)

        full_entry_count = int(len(canonical_entry_ids))
        representative_count = int(len(entry_ids))
        unique_ids, orbit_sizes = np.unique(canonical_entry_ids, return_counts=True)
        del unique_ids
        size_values, size_counts = np.unique(orbit_sizes, return_counts=True)
        orbit_size_histogram = tuple(
            (int(size), int(count))
            for size, count in zip(size_values.tolist(), size_counts.tolist())
        )

        scale_differs = ~np.isclose(canonical_scale_signs, 1.0)
        sign_metadata_count = int(np.count_nonzero(scale_differs))
        negative_scale_count = int(np.count_nonzero(canonical_scale_signs < 0))

        unreduced_payload_bytes = int(full_entry_count * np.dtype(self.dtype).itemsize)
        reconstructed_payload_bytes = int(
            representative_count * np.dtype(self.dtype).itemsize
        )
        metadata_payload_bytes = int(canonical_entry_ids.nbytes + canonical_scales.nbytes)

        max_reconstruction_error = None
        l2_reconstruction_error = None
        if reference_data is None:
            if self.table_data_is_symmetry_reduced:
                reference_data = None
            else:
                reference_data = self.data
        if reference_data is not None:
            reference_data = np.asarray(reference_data, dtype=self.dtype)
            if reference_data.shape[0] != full_entry_count:
                raise ValueError(
                    "reference_data must be indexed by full table entry ids; "
                    f"expected length {full_entry_count}, got {reference_data.shape[0]}"
                )

        if reference_data is not None and np.all(
            np.isfinite(reference_data[canonical_entry_ids])
        ) and np.all(np.isfinite(reference_data)):
            reconstructed = self.reconstruct_full_table_from_symmetry(reference_data)
            errors = np.abs(reconstructed - reference_data)
            max_reconstruction_error = float(np.max(errors))
            l2_reconstruction_error = float(np.linalg.norm(errors))

        return SymmetryReductionDiagnostics(
            full_entry_count=full_entry_count,
            representative_count=representative_count,
            compression_ratio=float(full_entry_count / representative_count),
            orbit_size_histogram=orbit_size_histogram,
            sign_metadata_count=sign_metadata_count,
            negative_scale_count=negative_scale_count,
            unreduced_payload_bytes=unreduced_payload_bytes,
            reconstructed_payload_bytes=reconstructed_payload_bytes,
            metadata_payload_bytes=metadata_payload_bytes,
            max_reconstruction_error=max_reconstruction_error,
            l2_reconstruction_error=l2_reconstruction_error,
        )

    @memoize_method
    def _get_case_target_points(self):
        geom_dtype = self._get_geom_dtype()
        target_points = np.empty(
            (self.dim, self.n_cases, self.n_q_points), dtype=geom_dtype
        )

        q_offsets = (
            np.asarray(self.q_points, dtype=geom_dtype)
            - np.asarray(self.center, dtype=geom_dtype)
        ).T
        for case_index in range(self.n_cases):
            case_vec = np.asarray(
                self.interaction_case_vecs[case_index], dtype=geom_dtype
            )
            vec = case_vec / 4.0 * self.source_box_extent
            new_cntr = (
                np.ones(self.dim, dtype=geom_dtype) * (0.5 * self.source_box_extent)
                + vec
            )

            if int(np.max(np.abs(case_vec))) == 0:
                new_size = geom_dtype(1)
            else:
                new_size = geom_dtype(np.max(np.abs(case_vec) - 2.0) / 2.0)

            target_points[:, case_index, :] = (
                new_cntr.reshape(self.dim, 1) + new_size * q_offsets
            )

        return target_points

    @memoize_method
    def _get_all_mode_axes(self):
        axes = np.empty((self.n_q_points, self.dim), dtype=np.int32)
        residual = np.arange(self.n_q_points, dtype=np.int64)
        for axis in range(self.dim - 1, -1, -1):
            axes[:, axis] = residual % self.quad_order
            residual //= self.quad_order
        return axes

    def _symmetry_source_direction_key(self, symmetry_source_direction=None):
        direction = (
            self.symmetry_source_direction
            if symmetry_source_direction is None
            else symmetry_source_direction
        )

        if direction is None:
            return None

        direction_arr = np.asarray(direction, dtype=np.float64).ravel()
        expected_dim = int(self.dim)
        if direction_arr.size != expected_dim:
            raise ValueError(
                "symmetry_source_direction has incompatible shape "
                f"{direction_arr.shape}; expected ({expected_dim},)"
            )

        if not np.all(np.isfinite(direction_arr)):
            raise ValueError(
                "symmetry_source_direction must contain only finite values"
            )

        return tuple(float(val) for val in direction_arr.tolist())

    def _get_online_symmetry_maps(self, symmetry_source_direction=None):
        direction_key = self._symmetry_source_direction_key(symmetry_source_direction)
        return self._get_online_symmetry_maps_cached(direction_key)

    def _get_orbit_reconstruction_maps(self, symmetry_source_direction=None):
        direction_key = self._symmetry_source_direction_key(symmetry_source_direction)
        return self._get_orbit_reconstruction_maps_cached(direction_key)

    @memoize_method
    def _get_orbit_reconstruction_maps_cached(self, symmetry_source_direction_key):
        runtime_source_direction = None
        if symmetry_source_direction_key is not None:
            runtime_source_direction = np.asarray(
                symmetry_source_direction_key,
                dtype=np.float64,
            )
            expected_shape = (int(self.dim),)
            if runtime_source_direction.shape != expected_shape:
                raise ValueError(
                    "symmetry_source_direction has incompatible shape "
                    f"{runtime_source_direction.shape}; expected {expected_shape}"
                )

        all_mode_axes = self._get_all_mode_axes()
        case_vecs = np.asarray(self.interaction_case_vecs, dtype=np.int32)
        multi_shape = (self.quad_order,) * self.dim

        from itertools import permutations, product

        kernel = self.integral_knl
        self._attach_directional_symmetry_metadata(
            kernel,
            runtime_source_direction,
        )
        kernel_constraint, kernel_sign_eval = _kernel_symmetry_meta(kernel)

        mode_maps = []
        case_maps = []
        transform_signs = []
        transform_signatures = []

        for sign_tuple in product([-1, 1], repeat=self.dim):
            sgn = np.asarray(sign_tuple, dtype=np.int32)
            neg_axes = sgn < 0

            for perm_tuple in permutations(range(self.dim)):
                if not kernel_constraint(sign_tuple, perm_tuple):
                    continue

                perm = np.asarray(perm_tuple, dtype=np.int32)

                mapped_axes = all_mode_axes
                if np.any(neg_axes):
                    mapped_axes = mapped_axes.copy()
                    mapped_axes[:, neg_axes] = (
                        self.quad_order - 1 - mapped_axes[:, neg_axes]
                    )
                mapped_axes = mapped_axes[:, perm]
                mode_maps.append(
                    np.ravel_multi_index(mapped_axes.T, multi_shape).astype(np.int32)
                )

                mapped_case_vecs = case_vecs * sgn
                mapped_case_vecs = mapped_case_vecs[:, perm]
                encoded = np.array(
                    [
                        self.case_encode(case_vec.tolist())
                        for case_vec in mapped_case_vecs
                    ],
                    dtype=np.int64,
                )
                case_maps.append(self.case_indices[encoded].astype(np.int32))

                transform_sign = int(kernel_sign_eval(sign_tuple, perm_tuple))
                if transform_sign not in {-1, 1}:
                    raise RuntimeError(
                        "kernel symmetry transform sign must be +/-1, got "
                        f"{transform_sign}"
                    )
                transform_signs.append(transform_sign)
                transform_signatures.append(
                    (
                        tuple(int(val) for val in sign_tuple),
                        tuple(int(val) for val in perm_tuple),
                    )
                )

        if not mode_maps:
            mode_maps = [np.arange(self.n_q_points, dtype=np.int32)]
            case_maps = [np.arange(self.n_cases, dtype=np.int32)]
            transform_signs = [1]
            transform_signatures = [((1,) * self.dim, tuple(range(self.dim)))]

        return {
            "transform_qpoint_map": np.ascontiguousarray(
                np.vstack(mode_maps), dtype=np.int32
            ),
            "transform_case_map": np.ascontiguousarray(
                np.vstack(case_maps), dtype=np.int32
            ),
            "transform_signs": np.asarray(transform_signs, dtype=np.int8),
            "transform_signatures": tuple(transform_signatures),
        }

    @memoize_method
    def _get_online_symmetry_maps_cached(self, symmetry_source_direction_key):
        rmaps = self._get_orbit_reconstruction_maps_cached(symmetry_source_direction_key)
        t_qmap = rmaps["transform_qpoint_map"]
        t_cmap = rmaps["transform_case_map"]
        t_signs = rmaps["transform_signs"]
        t_sigs = rmaps["transform_signatures"]
        if len(t_signs) == 0:
            raise RuntimeError("failed to select online symmetry transform")

        mode_qpoint_map = np.empty((self.n_q_points, self.n_q_points), dtype=np.int32)
        mode_case_map = np.empty((self.n_q_points, self.n_cases), dtype=np.int32)
        mode_case_scale = np.empty((self.n_q_points, self.n_cases), dtype=np.int8)
        sig_tiebreakers = [
            (0 if int(t_signs[i]) > 0 else 1, t_sigs[i][1], tuple(0 if v > 0 else 1 for v in t_sigs[i][0]))
            for i in range(len(t_signs))
        ]
        for sm in range(self.n_q_points):
            best = min(range(len(t_signs)), key=lambda i: (int(t_qmap[i, sm]), sig_tiebreakers[i]))
            mode_qpoint_map[sm, :] = t_qmap[best]
            mode_case_map[sm, :] = t_cmap[best]
            mode_case_scale[sm, :] = np.int8(t_signs[best])

        return {
            "mode_qpoint_map": mode_qpoint_map,
            "mode_case_map": mode_case_map,
            "mode_case_scale": mode_case_scale,
        }

    def _get_orbit_canonical_info(self):
        """Canonicalize (source_mode, target_mode, case) under full group action."""

        cache_key = self._orbit_cache_key()
        cached = self._orbit_info_cache.get(cache_key)
        if cached is not None:
            return cached

        cached = _ORBIT_CANONICAL_CACHE.get(cache_key)
        if cached is not None:
            self._orbit_info_cache[cache_key] = cached
            return cached

        all_mode_axes = self._get_all_mode_axes()

        n_entries = self.n_cases * self.n_pairs
        n_q_points_i64 = np.int64(self.n_q_points)
        n_pairs_i64 = np.int64(self.n_pairs)

        reconstruction_maps = self._get_orbit_reconstruction_maps()
        mode_maps = reconstruction_maps["transform_qpoint_map"]
        case_maps = reconstruction_maps["transform_case_map"]
        transform_signs = reconstruction_maps["transform_signs"]

        # Because G is a finite group and entry_id = case_id * n_pairs + pair_id
        # is lexicographic in case_id first, min_{g in G} g(c, pair) can only be
        # attained by group elements g with g(c) == c_min = min(c, min_g g(c)).
        # Evaluating only those <=|Stab(c)| elements per case keeps working sets
        # in cache and cuts 3D work by ~30-100x with bit-identical results.
        canonical_entry_ids = np.empty(n_entries, dtype=np.int64)
        best_signs = np.empty(n_entries, dtype=np.int8)
        n_groups = len(mode_maps)
        mapped_pairs_by_g = [
            (
                mode_maps[g].astype(np.int64)[:, None] * n_q_points_i64
                + mode_maps[g].astype(np.int64)[None, :]
            ).ravel()
            for g in range(n_groups)
        ]
        case_maps_arr = np.asarray(case_maps, dtype=np.int64)
        transform_signs_i8 = [np.int8(s) for s in transform_signs]
        identity_pairs = np.arange(n_pairs_i64, dtype=np.int64)

        # Check whether the accepted transforms form a closed subgroup under
        # composition (a nearly-symmetric directional vector tolerated by
        # np.allclose can admit non-closed generators). When closed, min_{g in G}
        # is idempotent so every canonical representative is already attained
        # inside self-minimal cases (c_min == cid), avoiding an O(n_entries log n)
        # global sort.
        transform_sigs = {
            (
                np.asarray(m, dtype=np.int32).tobytes(),
                np.asarray(c, dtype=np.int32).tobytes(),
            )
            for m, c in zip(mode_maps, case_maps, strict=True)
        }
        transforms_closed = all(
            (
                np.asarray(m1, dtype=np.int32)[m2].tobytes(),
                np.asarray(c1, dtype=np.int32)[c2].tobytes(),
            )
            in transform_sigs
            for m1, c1 in zip(mode_maps, case_maps, strict=True)
            for m2, c2 in zip(mode_maps, case_maps, strict=True)
        )

        canon_chunks: list[np.ndarray] = []
        for cid in range(self.n_cases):
            c_images = case_maps_arr[:, cid]
            c_min = min(cid, int(np.min(c_images)))
            if c_min < cid:
                best_pair = np.full(int(n_pairs_i64), n_pairs_i64, dtype=np.int64)
                best_sgn = np.ones(int(n_pairs_i64), dtype=np.int8)
            else:
                best_pair = identity_pairs.copy()
                best_sgn = np.ones(int(n_pairs_i64), dtype=np.int8)

            matching_g = np.flatnonzero(c_images == c_min)
            if c_min < cid and matching_g.size == 1:
                g0 = int(matching_g[0])
                best_pair = mapped_pairs_by_g[g0]
                best_sgn.fill(transform_signs_i8[g0])
            else:
                for g_raw in matching_g.tolist():
                    mp = mapped_pairs_by_g[g_raw]
                    better = mp < best_pair
                    if np.any(better):
                        best_pair = np.where(better, mp, best_pair)
                        best_sgn = np.where(better, transform_signs_i8[g_raw], best_sgn)

            base = cid * int(n_pairs_i64)
            chunk = np.int64(c_min) * n_pairs_i64 + best_pair
            canonical_entry_ids[base : base + int(n_pairs_i64)] = chunk
            best_signs[base : base + int(n_pairs_i64)] = best_sgn
            if transforms_closed and c_min == cid:
                canon_chunks.append(np.unique(chunk))

        if transforms_closed:
            invariant_entry_ids = (
                np.concatenate(canon_chunks)
                if canon_chunks
                else np.empty(0, dtype=np.int64)
            )
        else:
            invariant_entry_ids = np.unique(canonical_entry_ids)
        canonical_scales = best_signs.astype(self.dtype)

        source_mode_indices = (
            (invariant_entry_ids % n_pairs_i64) // n_q_points_i64
        ).astype(np.int32)
        target_point_indices = (invariant_entry_ids % n_q_points_i64).astype(np.int32)
        case_indices = (invariant_entry_ids // n_pairs_i64).astype(np.int32)
        mode_axes = np.ascontiguousarray(
            all_mode_axes[source_mode_indices], dtype=np.int32
        )

        result = {
            "entry_ids": invariant_entry_ids,
            "canonical_entry_ids": canonical_entry_ids,
            "canonical_scales": canonical_scales,
            "case_indices": case_indices,
            "target_point_indices": target_point_indices,
            "source_mode_indices": source_mode_indices,
            "mode_axes": mode_axes,
        }
        _ORBIT_CANONICAL_CACHE[cache_key] = result
        self._orbit_info_cache[cache_key] = result
        return result

    @staticmethod
    def _attach_directional_symmetry_metadata(kernel, source_direction):
        seen = set()
        stack = [kernel]
        while stack:
            knl = stack.pop()
            if knl is None:
                continue
            obj_id = id(knl)
            if obj_id in seen:
                continue
            seen.add(obj_id)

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

    def _record_build_routing(self, routing, reason=None):
        """Record which DuffyRadial builder produced this table's data.

        ``routing`` is one of :data:`DUFFY_BUILD_ROUTINGS`; ``reason`` is the
        ``"<ExceptionType>: <message>"`` that forced a ``scalar-fallback`` and
        is ``None`` for every other routing.  The builder's
        :data:`DUFFY_BUILDER_REVISION` is recorded with it.
        """
        routing = str(routing)
        if routing not in DUFFY_BUILD_ROUTINGS:
            raise ValueError(
                f"unknown DuffyRadial build routing {routing!r}; expected one "
                "of " + ", ".join(DUFFY_BUILD_ROUTINGS)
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
            base_kernel = get_base()
        except Exception:
            return False

        return base_kernel is self.integral_knl

    def _iter_kernel_wrapper_chain(self):
        kernel = self.integral_knl
        while kernel is not None:
            yield kernel
            kernel = getattr(kernel, "inner_kernel", None)

    def _directional_source_names(self):
        names = []
        seen = set()

        for kernel in self._iter_kernel_wrapper_chain():
            if kernel.__class__.__name__ != "DirectionalSourceDerivative":
                continue

            dir_vec_name = str(getattr(kernel, "dir_vec_name", ""))
            if not dir_vec_name:
                continue

            if dir_vec_name not in seen:
                names.append(dir_vec_name)
                seen.add(dir_vec_name)

        return tuple(names)

    def _has_directional_source_wrapper(self):
        return bool(self._directional_source_names())

    def _directional_source_component_names(self):
        component_names = []
        for dir_vec_name in self._directional_source_names():
            for iaxis in range(self.dim):
                component_names.append(f"{dir_vec_name}{iaxis}")
        return tuple(component_names)

    def _effective_loopy_kernel(self):
        knl = self.integral_knl
        if knl is not None and self._has_directional_source_wrapper():
            get_base = getattr(knl, "get_base_kernel", None)
            if callable(get_base):
                try:
                    return get_base()
                except Exception:
                    return knl
        return knl

    def _get_fused_duffy_expr_maps(self):
        knl = self._effective_loopy_kernel()
        get_tf = getattr(knl, "get_code_transformer", None) if knl is not None else None
        return [get_tf()] if callable(get_tf) else []

    def _prepare_loopy_kernel_for_integral_kernel(self, loopy_knl):
        """Apply kernel-specific loopy callable registrations if needed."""
        knl = self._effective_loopy_kernel()
        prepare = getattr(knl, "prepare_loopy_kernel", None) if knl is not None else None
        return loopy_knl if prepare is None else prepare(loopy_knl)

    def _extract_integral_kernel_runtime_kwargs(self, kwargs):
        get_args = getattr(self.integral_knl, "get_args", None) if self.integral_knl is not None else None
        if get_args is None:
            return {}

        kernel_kwargs = {}
        required_names = []
        for kernel_arg in get_args():
            name = getattr(getattr(kernel_arg, "loopy_arg", None), "name", None)
            if not name:
                continue
            required_names.append(name)
            if name in kwargs:
                value = kwargs[name]
                if not isinstance(value, numbers.Number) or not np.isfinite(value):
                    raise TypeError(
                        f"Invalid kernel parameter value for DuffyRadial table build: "
                        f"{name}={value!r} (expected finite numeric scalar)"
                    )
                kernel_kwargs[name] = value

        def _coerce_real_scalar(name, value):
            if isinstance(value, np.ndarray):
                flat = value.ravel()
                if flat.size != 1:
                    raise TypeError(
                        f"Invalid directional source parameter value for DuffyRadial "
                        f"table build: {name} has {flat.size} entries (expected scalar)"
                    )
                value = flat[0]
            if not isinstance(value, numbers.Number):
                raise TypeError(
                    f"Invalid directional source parameter value for DuffyRadial "
                    f"table build: {name}={value!r} (expected numeric scalar)"
                )
            vc = np.complex128(value)
            if not np.isfinite(vc) or not np.isclose(np.imag(vc), 0.0):
                raise TypeError(
                    f"Invalid directional source parameter value for DuffyRadial "
                    f"table build: {name}={value!r} (expected finite real scalar)"
                )
            return float(np.real(vc))

        for dir_vec_name in self._directional_source_names():
            comp_names = [f"{dir_vec_name}{iaxis}" for iaxis in range(self.dim)]
            has_vec = dir_vec_name in kwargs
            has_comps = [n in kwargs for n in comp_names]

            if has_vec and any(has_comps):
                raise TypeError(
                    f"Directional source parameters for DuffyRadial table build are "
                    f"ambiguous for {dir_vec_name!r}; provide either {dir_vec_name!r} "
                    "or component-wise entries, not both"
                )
            if has_vec:
                raw_vec = np.asarray(kwargs[dir_vec_name])
                if np.iscomplexobj(raw_vec):
                    imag = np.imag(np.asarray(raw_vec, dtype=np.complex128)).ravel()
                    if imag.size and not np.all(np.isclose(imag, 0.0)):
                        raise TypeError(
                            f"Invalid directional source parameter value for DuffyRadial "
                            f"table build: {dir_vec_name!r} must be real"
                        )
                    raw_vec = np.real(raw_vec)
                vec = np.asarray(raw_vec, dtype=np.float64).ravel()
                if vec.size != self.dim:
                    raise ValueError(
                        f"Invalid directional source parameter value for DuffyRadial "
                        f"table build: {dir_vec_name!r} must have length {self.dim}, got {vec.size}"
                    )
                if not np.all(np.isfinite(vec)):
                    raise TypeError(
                        f"Invalid directional source parameter value for DuffyRadial "
                        f"table build: {dir_vec_name!r} must contain finite values"
                    )
                for iaxis, cname in enumerate(comp_names):
                    kernel_kwargs[cname] = float(vec[iaxis])
            elif all(has_comps):
                for cname in comp_names:
                    kernel_kwargs[cname] = _coerce_real_scalar(cname, kwargs[cname])
            else:
                missing_c = [n for ok, n in zip(has_comps, comp_names) if not ok]
                raise ValueError(
                    "Missing directional source parameter value(s) for DuffyRadial "
                    f"table build: {', '.join(missing_c)}"
                )

        missing = sorted(n for n in required_names if n not in kernel_kwargs)
        if missing:
            raise ValueError(
                "Missing required kernel parameter value(s) for DuffyRadial "
                f"table build: {', '.join(missing)}"
            )
        return kernel_kwargs

    @memoize_method
    def _get_fused_invariant_duffy_table_tunit(self):
        from sumpy.assignment_collection import SymbolicAssignmentCollection
        from sumpy.codegen import to_loopy_insns
        from sumpy.symbolic import make_sym_vector

        geom_dtype = self._get_geom_dtype()
        batched_value_dtype = self._get_batched_accumulation_dtype()

        dvec = make_sym_vector("d", self.dim)
        sac = SymbolicAssignmentCollection()
        result_name = sac.assign_unique(
            "knl_val",
            self.integral_knl.postprocess_at_target(
                self.integral_knl.postprocess_at_source(
                    self.integral_knl.get_expression(dvec), dvec
                ),
                dvec,
            ),
        )
        sac.run_global_cse()
        loopy_insns = to_loopy_insns(
            sac.assignments.items(),
            vector_names=set(),
            pymbolic_expr_maps=self._get_fused_duffy_expr_maps(),
            retain_names=[result_name],
            complex_dtype=np.complex128,
        )
        quad_inames = frozenset(["itgt", "iorth", "inode"])
        quad_kernel_insns = [
            insn.copy(
                within_inames=insn.within_inames | quad_inames,
                predicates=frozenset(getattr(insn, "predicates", frozenset()))
                | frozenset(["active"]),
            )
            for insn in loopy_insns
        ]
        scaling_assignment = lp.Assignment(
            id=None,
            assignee="knl_scaling",
            expression=kernel_global_scaling_const_to_pymbolic(self.integral_knl),
            temp_var_type=lp.Optional(),
            within_inames=quad_inames,
        )

        kernel_arg_types = []
        kernel_arg_names = set()
        if self.integral_knl is not None:
            get_args = getattr(self.integral_knl, "get_args", None)
            if get_args is not None:
                for kernel_arg in get_args():
                    loopy_arg = getattr(kernel_arg, "loopy_arg", None)
                    if loopy_arg is not None:
                        kernel_arg_names.add(loopy_arg.name)
                        kernel_arg_types.append(loopy_arg)

        for component_name in self._directional_source_component_names():
            if component_name not in kernel_arg_names:
                kernel_arg_names.add(component_name)
                kernel_arg_types.append(lp.ValueArg(component_name, geom_dtype))

        use_target_minus_source = _kernel_uses_target_minus_source_displacement(
            self.integral_knl
        )
        interp_eps = 8 * np.finfo(np.dtype(geom_dtype)).eps
        orth_setup = []
        node_setup = []
        basis_setup = []
        len_terms = []
        dist_terms = []
        mode_basis_terms = []
        basis_temps = []

        for iaxis in range(self.dim):
            len_name = f"len{iaxis}"
            sgn_name = f"sgn{iaxis}"
            q_name = f"q{iaxis}"
            d_name = f"d{iaxis}"
            dist_expr = (
                f"target_points[{iaxis}, itgt] - {q_name}"
                if use_target_minus_source
                else f"{q_name} - target_points[{iaxis}, itgt]"
            )
            orth_setup.extend(
                [
                    f"<> {len_name} = orth_lens[{iaxis}, iorth]",
                    f"<> {sgn_name} = orth_signs[{iaxis}, iorth]",
                ]
            )
            node_setup.extend(
                [
                    f"<> {q_name} = decomposition_targets[{iaxis}, itgt] + {sgn_name} * {len_name} * cone_u[{iaxis}, inode]",
                    f"<> {d_name} = {dist_expr}",
                ]
            )
            len_terms.append(len_name)
            dist_terms.append(d_name)
            if self.quad_order == 1:
                mode_basis_terms.append("1")
            else:
                tol_name = f"interp_tol{iaxis}"
                hit_any_name = f"hit_any{iaxis}"
                den_name = f"den{iaxis}"
                b_arr = f"basis{iaxis}"
                basis_temps.append(
                    lp.TemporaryVariable(
                        b_arr,
                        dtype=geom_dtype,
                        shape=("q_order",),
                        address_space=lp.AddressSpace.PRIVATE,
                    )
                )
                basis_setup.extend(
                    [
                        f"<> {tol_name} = {interp_eps} * source_box_extent",
                        f"<> {hit_any_name} = sum(jq, (1 if abs({q_name} - interp_nodes[jq]) < {tol_name} else 0))",
                        f"<> {den_name} = sum(jq, (0 if abs({q_name} - interp_nodes[jq]) < {tol_name} else bary_w[jq] / ({q_name} - interp_nodes[jq])))",
                        "for jq2",
                        f"    {b_arr}[jq2] = ((1 if abs({q_name} - interp_nodes[jq2]) < {tol_name} else 0) if {hit_any_name} > 0 else (bary_w[jq2] / ({q_name} - interp_nodes[jq2])) / {den_name})",
                        "end",
                    ]
                )
                mode_basis_terms.append(f"{b_arr}[mode_i[{iaxis}, imode]]")

        dist2_expr = " + ".join(f"{dn} * {dn}" for dn in dist_terms)
        orth_vol_expr = " * ".join(len_terms)
        mode_basis_expr = " * ".join(mode_basis_terms)
        orth_body = "\n".join(f"                    {line}" for line in orth_setup)
        node_body = "\n".join(f"                        {line}" for line in node_setup)
        basis_body = "\n".join(f"                        {line}" for line in basis_setup)

        tunit = lp.make_kernel(
            [
                "{[itgt, inode, jq, jq2]: 0<=itgt<n_targets and 0<=inode<n_nodes and 0<=jq<q_order and 0<=jq2<q_order}",
                "{[imode_init]: mode_beg<=imode_init<mode_end}",
                "{[iorth, imode]: orth_beg<=iorth<orth_end and mode_beg<=imode<mode_end}",
            ],
            [
                f"""
            for itgt
                <> mode_beg = tgt_mode_starts[itgt]
                <> mode_end = tgt_mode_starts[itgt + 1]
                <> orth_beg = tgt_orth_starts[itgt]
                <> orth_end = tgt_orth_starts[itgt + 1]
                for imode_init
                    result[imode_init] = 0 {{id=init_res}}
                end
                for iorth
{orth_body}
                    <> orth_vol = {orth_vol_expr}
                    for inode
{node_body}
                        <> active = ({dist2_expr} > 0)
                        <> quad_w = cone_jac_base[inode] * orth_vol
{basis_body}
                    end
                end
            end"""
            ]
            + quad_kernel_insns
            + [scaling_assignment]
            + [
                f"""
            for itgt, iorth, inode
                <> kw = (knl_val * knl_scaling * quad_w if active else 0)
                for imode
                    result[imode] = result[imode] + kw * ({mode_basis_expr}) {{id=accum_res, dep=init_res, nosync=init_res}}
                end
            end"""
            ],
            [
                lp.ValueArg(
                    "dim,n_targets,n_entries,n_orthants,n_nodes,q_order", np.int32
                ),
                lp.ValueArg("source_box_extent", geom_dtype),
                lp.GlobalArg("target_points", geom_dtype, "dim,n_targets"),
                lp.GlobalArg("decomposition_targets", geom_dtype, "dim,n_targets"),
                lp.GlobalArg("tgt_mode_starts", np.int32, "n_targets + 1"),
                lp.GlobalArg("tgt_orth_starts", np.int32, "n_targets + 1"),
                lp.GlobalArg("orth_signs", geom_dtype, "dim,n_orthants"),
                lp.GlobalArg("orth_lens", geom_dtype, "dim,n_orthants"),
                lp.GlobalArg("cone_u", geom_dtype, "dim,n_nodes"),
                lp.GlobalArg("cone_jac_base", geom_dtype, "n_nodes"),
                lp.GlobalArg("interp_nodes", geom_dtype, "q_order"),
                lp.GlobalArg("bary_w", geom_dtype, "q_order"),
                lp.GlobalArg("mode_i", np.int32, "dim,n_entries"),
            ]
            + kernel_arg_types
            + basis_temps
            + [
                lp.GlobalArg(
                    "result",
                    batched_value_dtype,
                    "n_entries",
                    is_input=False,
                    is_output=True,
                ),
                lp.TemporaryVariable("knl_scaling", batched_value_dtype),
            ],
            name="duffy_invariant_fused_table",
            silenced_warnings=["write_race(init_res)", "write_race(accum_res)"],
            lang_version=(2018, 2),
        )
        tunit = lp.fix_parameters(tunit, dim=self.dim)
        tunit = self._prepare_loopy_kernel_for_integral_kernel(tunit)
        tunit = lp.set_options(tunit, return_dict=True, no_numpy=True)
        tunit = lp.split_iname(tunit, "itgt", 32, outer_tag="g.0", inner_tag="l.0")
        tunit = lp.tag_inames(tunit, {"jq": "unr", "jq2": "unr"})
        tunit = lp.remove_unused_inames(tunit)
        return tunit

    def _get_fused_invariant_duffy_table_program(self, queue, n_entries, n_nodes):
        """Return the fused Duffy table program with ``q_order`` fixed and
        ``n_entries`` / ``n_nodes`` passed at runtime."""
        del queue, n_entries, n_nodes
        return self._get_fused_invariant_duffy_table_program_cached()

    @memoize_method
    def _get_fused_invariant_duffy_table_program_cached(self):
        cache_key = (
            self.dim,
            self.quad_order,
            repr(self.integral_knl),
            np.dtype(self._get_geom_dtype()).str,
            np.dtype(self._get_batched_accumulation_dtype()).str,
        )
        cached = _FUSED_DUFFY_TUNIT_CACHE.get(cache_key)
        if cached is not None:
            return cached
        prg = lp.fix_parameters(
            self._get_fused_invariant_duffy_table_tunit(),
            q_order=self.quad_order,
        )
        _FUSED_DUFFY_TUNIT_CACHE[cache_key] = prg
        return prg

    @memoize_method
    def _get_duffy_radial_node_data(
        self,
        radial_rule,
        regular_quad_order,
        radial_quad_order,
        mp_dps,
    ):
        from itertools import permutations, product

        geom_dtype = self._get_geom_dtype()
        dim = self.dim

        if dim == 1:
            regular_nodes = np.zeros((1, 0), dtype=geom_dtype)
            regular_weights = np.ones(1, dtype=geom_dtype)
        else:
            regular_nodes, regular_weights = squad._duffy_regular_nodes_weights(
                dim - 1, regular_quad_order
            )
            regular_nodes = np.asarray(regular_nodes, dtype=geom_dtype)
            regular_weights = np.asarray(regular_weights, dtype=geom_dtype)

        rho_nodes, rho_weights = squad._duffy_radial_nodes_weights(
            radial_rule, radial_quad_order, mp_dps
        )
        rho_nodes = np.asarray(rho_nodes, dtype=geom_dtype)
        rho_weights = np.asarray(rho_weights, dtype=geom_dtype)

        sign_vectors = np.asarray(list(product((-1.0, 1.0), repeat=dim)), dtype=geom_dtype)
        axis_perms = list(permutations(range(dim)))
        n_reg = len(regular_weights)
        n_rho = len(rho_weights)
        n_cone = n_reg * n_rho

        # Build cumulative products u_ordered[k, ireg, irho] = rho * prod_{j<k} tail_j
        u_ordered = np.empty((dim, n_reg, n_rho), dtype=geom_dtype)
        u_ordered[0] = rho_nodes[None, :]
        for k in range(1, dim):
            u_ordered[k] = u_ordered[k - 1] * regular_nodes[:, k - 1 : k]
        u_ordered = u_ordered.reshape(dim, n_cone)

        jac_cone = (rho_nodes[None, :] ** (dim - 1)) * (
            regular_weights[:, None] * rho_weights[None, :]
        )
        for k in range(1, dim - 1):
            jac_cone = jac_cone * (regular_nodes[:, k - 1 : k] ** (dim - 1 - k))
        jac_cone = jac_cone.reshape(n_cone)

        n_perms = len(axis_perms)
        n_signs = len(sign_vectors)
        n_nodes = n_signs * n_perms * n_cone

        u_all_perms = np.empty((dim, n_perms, n_cone), dtype=geom_dtype)
        for iperm, perm in enumerate(axis_perms):
            for k, axis in enumerate(perm):
                u_all_perms[axis, iperm] = u_ordered[k]
        u_per_sign = u_all_perms.reshape(dim, n_perms * n_cone)

        cone_u = np.ascontiguousarray(u_per_sign, dtype=geom_dtype)
        cone_jac_base = np.ascontiguousarray(np.tile(jac_cone, n_perms), dtype=geom_dtype)
        node_u = np.ascontiguousarray(
            np.tile(u_per_sign, (1, n_signs)), dtype=geom_dtype
        )
        node_sign = np.ascontiguousarray(
            np.repeat(sign_vectors.T, n_perms * n_cone, axis=1), dtype=geom_dtype
        )
        node_jac_base = np.ascontiguousarray(
            np.tile(jac_cone, n_signs * n_perms), dtype=geom_dtype
        )

        return {
            "n_nodes": n_nodes,
            "node_u": node_u,
            "node_sign": node_sign,
            "node_jac_base": node_jac_base,
            "n_cone_nodes": n_perms * n_cone,
            "cone_u": cone_u,
            "cone_jac_base": cone_jac_base,
            "sign_vectors": sign_vectors,
        }

    def _batched_duffy_values_for_local_indices(
        self,
        queue,
        invariant_info,
        local_entry_indices,
        radial_rule,
        regular_quad_order,
        radial_quad_order,
        mp_dps,
        kernel_kwargs=None,
    ):
        local_entry_indices = np.asarray(local_entry_indices, dtype=np.int64)
        n_entries = int(local_entry_indices.size)
        if n_entries == 0:
            return np.empty(0, dtype=self.dtype)

        node_data = self._get_duffy_radial_node_data(
            radial_rule,
            regular_quad_order,
            radial_quad_order,
            mp_dps,
        )
        geom_dtype = self._get_geom_dtype()
        n_cone_nodes = node_data["n_cone_nodes"]

        all_target_points = self._get_case_target_points()
        case_indices = invariant_info["case_indices"][local_entry_indices]
        target_point_indices = invariant_info["target_point_indices"][
            local_entry_indices
        ]
        mode_axes = invariant_info["mode_axes"][local_entry_indices]

        # Group invariant entries by unique (case_id, target_point_id) so the
        # singular kernel and 1D Lagrange basis are evaluated ONCE per target
        # instead of once per (target, source_mode).
        tgt_keys = (
            case_indices.astype(np.int64) * np.int64(self.n_q_points)
            + target_point_indices.astype(np.int64)
        )
        order = np.argsort(tgt_keys, kind="stable")
        sorted_keys = tgt_keys[order]
        change = np.concatenate(([True], sorted_keys[1:] != sorted_keys[:-1], [True]))
        tgt_mode_starts = np.flatnonzero(change).astype(np.int32)
        n_targets = len(tgt_mode_starts) - 1

        first_pos = order[tgt_mode_starts[:-1]]
        uniq_cases = case_indices[first_pos]
        uniq_tpts = target_point_indices[first_pos]
        target_points = np.ascontiguousarray(
            all_target_points[:, uniq_cases, uniq_tpts], dtype=geom_dtype
        )
        decomp_targets = np.ascontiguousarray(
            np.clip(target_points, 0.0, self.source_box_extent), dtype=geom_dtype
        )
        mode_i = np.ascontiguousarray(mode_axes[order].T, dtype=np.int32)

        # Pre-filter active orthants (all axis lengths > 0) for each unique target
        sign_vecs = node_data["sign_vectors"]  # (2**dim, dim)
        extent = geom_dtype(self.source_box_extent)
        # lens_all: (n_targets, n_signs, dim)
        neg_mask = sign_vecs[None, :, :] < 0
        lens_all = np.where(
            neg_mask,
            decomp_targets.T[:, None, :],
            extent - decomp_targets.T[:, None, :],
        )
        active_orth = np.all(lens_all > 0, axis=2)  # (n_targets, n_signs)
        orth_counts = np.sum(active_orth, axis=1, dtype=np.int32)
        tgt_orth_starts = np.zeros(n_targets + 1, dtype=np.int32)
        tgt_orth_starts[1:] = np.cumsum(orth_counts, dtype=np.int32)
        t_idx, s_idx = np.nonzero(active_orth)
        n_orthants = int(len(t_idx))
        orth_signs = np.ascontiguousarray(sign_vecs[s_idx].T, dtype=geom_dtype)
        orth_lens = np.ascontiguousarray(lens_all[t_idx, s_idx].T, dtype=geom_dtype)

        xi, bw = self._get_barycentric_data()
        prg = self._get_fused_invariant_duffy_table_program(
            queue, n_entries, n_cone_nodes
        )

        queue_is_cl = isinstance(queue, cl.CommandQueue)
        if hasattr(prg, "executor"):
            prg_exec = (
                _get_fused_duffy_table_executor(queue.context, prg)
                if queue_is_cl
                else prg.executor()
            )
        else:
            prg_exec = prg

        if queue_is_cl:
            import pyopencl.array as cla
            wrap = lambda a, dt=geom_dtype: cla.to_device(
                queue, np.ascontiguousarray(a, dtype=dt)
            )
        else:
            wrap = lambda a, dt=geom_dtype: np.ascontiguousarray(a, dtype=dt)

        common_kwargs = dict(
            source_box_extent=extent,
            target_points=wrap(target_points),
            decomposition_targets=wrap(decomp_targets),
            tgt_mode_starts=wrap(tgt_mode_starts, np.int32),
            tgt_orth_starts=wrap(tgt_orth_starts, np.int32),
            orth_signs=wrap(orth_signs),
            orth_lens=wrap(orth_lens),
            cone_u=wrap(node_data["cone_u"]),
            cone_jac_base=wrap(node_data["cone_jac_base"]),
            interp_nodes=wrap(xi),
            bary_w=wrap(bw),
            mode_i=wrap(mode_i, np.int32),
            **(kernel_kwargs or {}),
        )

        _, res = (
            prg_exec(queue, **common_kwargs)
            if queue_is_cl
            else prg_exec(**common_kwargs)
        )
        result_sorted = res["result"]
        if hasattr(result_sorted, "get"):
            result_sorted = result_sorted.get()
        result = np.empty_like(result_sorted)
        result[order] = result_sorted
        return self._entry_values_in_table_dtype(result, "Batched DuffyRadial kernel")

    def _entry_values_in_table_dtype(self, values, producer):
        """*values* as a contiguous array of this table's dtype.

        A kernel can be evaluated in complex arithmetic and still be real:
        2D Yukawa goes through a Hankel function of imaginary argument, and
        its values come out complex with a zero imaginary part.  A real table
        drops that part only when it is negligible against the real part,
        here at most ``256 eps`` of the largest real magnitude (and of 1), and
        refuses otherwise, naming *producer*: a genuinely complex kernel
        built into a real table is a caller's error, not a rounding residue.
        """
        values = np.asarray(values)
        table_dtype = np.dtype(self.dtype)
        if np.issubdtype(table_dtype, np.floating) and np.iscomplexobj(values):
            if values.size:
                imag_max = float(np.max(np.abs(np.imag(values))))
                real_scale = max(1.0, float(np.max(np.abs(np.real(values)))))
            else:
                imag_max = 0.0
                real_scale = 1.0

            imag_tol = 256.0 * np.finfo(np.float64).eps * real_scale
            if imag_max > imag_tol:
                raise RuntimeError(
                    f"{producer} produced non-negligible "
                    f"imaginary component for real table dtype (max imag "
                    f"{imag_max:.3e}, tol {imag_tol:.3e})"
                )

            values = np.real(values)

        return np.ascontiguousarray(values, dtype=self.dtype)


    def build_table_via_duffy_radial_batched(
        self,
        queue,
        radial_rule="tanh-sinh-fast",
        deg_theta=20,
        radial_quad_order=61,
        mp_dps=50,
        kernel_kwargs=None,
    ):
        """Populate this table via the target-grouped batched OpenCL Duffy-radial kernel."""
        _require_integrable_duffy_kernel(self.integral_knl)
        t_total_start = time.perf_counter()

        if self.dim not in (1, 2, 3):
            raise NotImplementedError(
                "batched DuffyRadial path currently supports dimensions 1-3"
            )
        if self.integral_knl is None:
            raise ValueError("batched DuffyRadial path requires integral_knl")
        if not _is_sumpy_kernel_like(self.integral_knl):
            raise TypeError(
                "batched DuffyRadial path requires a sumpy-like integral_knl "
                "with get_expression/get_global_scaling_const"
            )
        if radial_rule == "adaptive":
            raise ValueError("batched DuffyRadial path does not support adaptive rule")

        t_invariant_start = time.perf_counter()
        invariant_info = self._get_invariant_entry_info()
        t_invariant_end = time.perf_counter()
        invariant_entry_ids = invariant_info["entry_ids"]
        n_entries = len(invariant_entry_ids)

        if n_entries == 0:
            self._record_build_routing("batched")
            self.is_built = True
            self._progress_step(_DUFFY_PROGRESS_STAGES)
            t_total_end = time.perf_counter()
            self.last_duffy_build_timings = {
                "invariant_info_s": t_invariant_end - t_invariant_start,
                "quadrature_s": 0.0,
                "scatter_s": 0.0,
                "total_s": t_total_end - t_total_start,
                "n_entries": 0,
            }
            return

        local_entry_indices = np.arange(n_entries, dtype=np.int64)
        t_quadrature_start = time.perf_counter()
        table_host = self._batched_duffy_values_for_local_indices(
            queue,
            invariant_info,
            local_entry_indices,
            radial_rule,
            deg_theta,
            radial_quad_order,
            mp_dps,
            kernel_kwargs=kernel_kwargs,
        )
        t_quadrature_end = time.perf_counter()
        self._progress_step()

        t_scatter_start = time.perf_counter()
        self.set_reduced_table_data(invariant_entry_ids, table_host)
        t_scatter_end = time.perf_counter()
        self._progress_step()

        self._progress_step()
        self._record_build_routing("batched")
        self.is_built = True

        t_total_end = time.perf_counter()
        self.last_duffy_build_timings = {
            "invariant_info_s": t_invariant_end - t_invariant_start,
            "quadrature_s": t_quadrature_end - t_quadrature_start,
            "scatter_s": t_scatter_end - t_scatter_start,
            "symmetry_fill_s": 0.0,
            "total_s": t_total_end - t_total_start,
            "n_entries": int(n_entries),
        }

    def build_normalizer_table(self, pb=None):
        """Build mode integrals on ``[0, source_box_extent]**2`` for 2D log-scaled kernels."""
        assert self.dim == 2
        ref_nodes, ref_weights = np.polynomial.legendre.leggauss(self.quad_order)
        pts = 0.5 * self.source_box_extent * (ref_nodes + 1.0)
        wts = 0.5 * self.source_box_extent * ref_weights
        xi = np.asarray([p[1] for p in self.q_points[: self.quad_order]], dtype=np.float64)
        node_tol = 1024 * np.finfo(np.float64).eps * max(1.0, self.source_box_extent)
        if np.allclose(xi, pts, atol=node_tol, rtol=0.0):
            w1d = wts.astype(self.dtype)
        else:
            bary_w = barycentric_lagrange_weights(xi)
            w1d = np.array(
                [np.dot(wts, evaluate_lagrange_basis_1d(xi, k, pts, weights=bary_w)) for k in range(self.quad_order)],
                dtype=self.dtype,
            )
        self.mode_normalizers[:] = np.multiply.outer(w1d, w1d).reshape(-1)
        if pb is not None:
            pb.progress(self.n_q_points)

    def _progress_step(self, nsteps=1):
        if self.pb is not None and nsteps > 0:
            self.pb.progress(nsteps)

    def _resolve_duffy_build_config(self, build_config, queue, kernel_kwargs=None):
        default_reg = 2 if self.dim == 1 else (16 if self.dim == 3 else 20)
        default_rad = 41 if self.dim == 1 else 61
        reg = default_reg if _is_auto_quad_order(build_config.regular_quad_order) else int(build_config.regular_quad_order)
        rad = default_rad if _is_auto_quad_order(build_config.radial_quad_order) else int(build_config.radial_quad_order)
        self.last_duffy_order_selection = {
            "selected_regular_quad_order": reg,
            "selected_radial_quad_order": rad,
        }
        return dataclass_replace(build_config, regular_quad_order=reg, radial_quad_order=rad)

    def _build_table_via_duffy_radial_scalar(
        self,
        radial_rule,
        deg_theta,
        radial_quad_order,
        mp_dps,
        kernel_kwargs=None,
    ):
        reset_kernel_func = bool(kernel_kwargs) and self.integral_knl is not None
        previous_kernel_func = self.kernel_func
        if reset_kernel_func:
            self.kernel_func = sumpy_kernel_to_lambda(
                self.integral_knl,
                fallback_dim=self.dim,
                parameter_values=kernel_kwargs,
            )

        try:
            t_total_start = time.perf_counter()

            t_invariant_start = time.perf_counter()
            invariant_entry_ids = [
                int(entry_id)
                for entry_id in self._get_invariant_entry_info()["entry_ids"]
            ]
            t_invariant_end = time.perf_counter()
            self._progress_step()

            t_quadrature_start = time.perf_counter()
            # Collected first and cast once: an entry is complex whenever the
            # kernel is evaluated in complex arithmetic, and assigning it into
            # a real array would drop the imaginary part unchecked, behind a
            # ComplexWarning.
            entry_values = [
                self.compute_table_entry_duffy_radial(
                    entry_id,
                    radial_rule=radial_rule,
                    deg_theta=deg_theta,
                    radial_quad_order=radial_quad_order,
                    mp_dps=mp_dps,
                )[1]
                for entry_id in invariant_entry_ids
            ]
            table_values = self._entry_values_in_table_dtype(
                entry_values, "Scalar DuffyRadial quadrature"
            )
            t_quadrature_end = time.perf_counter()
            self._progress_step()

            # Keep table data symmetry-reduced to minimize cache/storage size.
            # Call progress step for the legacy "symmetry fill" stage even though
            # propagation is intentionally disabled.
            t_symmetry_fill_start = time.perf_counter()
            t_symmetry_fill_end = t_symmetry_fill_start
            self._progress_step()

            self.set_reduced_table_data(invariant_entry_ids, table_values)
            self.is_built = True

            t_total_end = time.perf_counter()
            self.last_duffy_build_timings = {
                "invariant_info_s": t_invariant_end - t_invariant_start,
                "quadrature_s": t_quadrature_end - t_quadrature_start,
                "scatter_s": 0.0,
                "symmetry_fill_s": t_symmetry_fill_end - t_symmetry_fill_start,
                "total_s": t_total_end - t_total_start,
                "n_entries": int(len(invariant_entry_ids)),
            }
        finally:
            if reset_kernel_func:
                self.kernel_func = previous_kernel_func

    def build_table_via_duffy_radial(
        self,
        radial_rule="tanh-sinh-fast",
        regular_quad_order=20,
        radial_quad_order=61,
        mp_dps=50,
        queue=None,
        cl_ctx=None,
        build_config=None,
        kernel_extra_kwargs=None,
        **kwargs,
    ):
        """Populate this table via batched or scalar Duffy-radial quadrature."""
        _require_integrable_duffy_kernel(self.integral_knl)
        if build_config is None:
            build_config = DuffyBuildConfig(
                radial_rule=radial_rule,
                regular_quad_order=regular_quad_order,
                radial_quad_order=radial_quad_order,
                mp_dps=mp_dps,
            )
        elif not isinstance(build_config, DuffyBuildConfig):
            raise TypeError("build_config must be a DuffyBuildConfig")

        if queue is not None and cl_ctx is not None and getattr(queue, "context", cl_ctx) != cl_ctx:
            raise ValueError("queue context does not match cl_ctx")
        if queue is None and cl_ctx is not None and self._supports_batched_duffy_builder():
            queue = cl.CommandQueue(cl_ctx)

        merged_kwargs = dict(kwargs)
        if kernel_extra_kwargs is not None:
            if not isinstance(kernel_extra_kwargs, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            merged_kwargs.update(kernel_extra_kwargs)
        kernel_kwargs = self._extract_integral_kernel_runtime_kwargs(merged_kwargs)
        build_config = self._resolve_duffy_build_config(build_config, queue=queue, kernel_kwargs=kernel_kwargs)
        kernel_name = self.integral_knl.__class__.__name__ if self.integral_knl is not None else "<no-sumpy-kernel>"
        logger.info(
            "[duffy:start] dim=%d q=%d kernel=%s level=%s extent=%.6g dtype=%s rule=%s regular_q=%s radial_q=%s",
            self.dim, self.quad_order, kernel_name, getattr(self, "source_box_level", "n/a"),
            float(self.source_box_extent), np.dtype(self.dtype).name,
            build_config.radial_rule, build_config.regular_quad_order, build_config.radial_quad_order,
        )

        if self.pb is not None:
            self.pb.draw()

        normalizer_s = 0.0
        self.has_normalizers = self.dim == 2
        if self.has_normalizers:
            t0 = time.perf_counter()
            self.build_normalizer_table(pb=self.pb)
            normalizer_s = time.perf_counter() - t0

        def _run_scalar(mode_label, err_prefix, reason=None):
            if not self._scalar_duffy_fallback_is_safe():
                raise RuntimeError(
                    f"{err_prefix} for wrapped kernel {kernel_name}; use a batched-capable "
                    "configuration to preserve wrapper postprocessing"
                )
            logger.info("[duffy:builder] mode=%s dim=%d kernel=%s", mode_label, self.dim, kernel_name)
            ret = self._build_table_via_duffy_radial_scalar(
                build_config.radial_rule,
                int(build_config.regular_quad_order),
                int(build_config.radial_quad_order),
                build_config.mp_dps,
                kernel_kwargs=kernel_kwargs,
            )
            self._record_build_routing(mode_label, reason=reason)
            return ret

        use_batched = False
        if build_config.radial_rule == "adaptive":
            return_value = _run_scalar("scalar-adaptive", "Adaptive DuffyRadial scalar build is not supported")
        else:
            if self.integral_knl is None:
                raise ValueError("DuffyRadial loopy builder requires sumpy_kernel (integral_knl)")
            if build_config.radial_rule not in {"tanh-sinh-fast", "tanh-sinh"}:
                raise ValueError("DuffyRadial loopy builder supports only tanh-sinh and tanh-sinh-fast radial rules")

            use_batched = self._supports_batched_duffy_builder() and queue is not None
            if use_batched:
                device_name = getattr(getattr(queue, "device", None), "name", "unknown")
                logger.info("[duffy:builder] mode=batched dim=%d kernel=%s device=%s", self.dim, kernel_name, device_name)
                try:
                    return_value = self.build_table_via_duffy_radial_batched(
                        queue,
                        radial_rule=build_config.radial_rule,
                        deg_theta=int(build_config.regular_quad_order),
                        radial_quad_order=int(build_config.radial_quad_order),
                        mp_dps=build_config.mp_dps,
                        kernel_kwargs=kernel_kwargs,
                    )
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    if not self._scalar_duffy_fallback_is_safe():
                        raise RuntimeError(
                            f"Batched DuffyRadial build failed for wrapped kernel {kernel_name}; "
                            "scalar fallback is disabled because it may drop wrapper postprocessing"
                        ) from exc
                    if _duffy_fallback_is_disabled():
                        raise RuntimeError(
                            f"Batched DuffyRadial build failed for {kernel_name} (dim={self.dim}) "
                            f"and the scalar fallback is refused because {DUFFY_NO_FALLBACK_ENV_VAR} is set: {reason}"
                        ) from exc
                    logger.warning(
                        "Batched DuffyRadial build failed for %s (%s); falling back to scalar builder",
                        kernel_name, type(exc).__name__, exc_info=exc,
                    )
                    warnings.warn(
                        f"Batched DuffyRadial table build failed for {kernel_name} (dim={self.dim}); "
                        f"falling back to the scalar per-entry builder: {reason}. "
                        f"Set {DUFFY_NO_FALLBACK_ENV_VAR}=1 to make this an error.",
                        RuntimeWarning, stacklevel=2,
                    )
                    return_value = _run_scalar("scalar-fallback", "Scalar fallback", reason=reason)
            else:
                return_value = _run_scalar("scalar", "Scalar DuffyRadial build is not supported")

        if self.last_duffy_build_timings is not None:
            self.last_duffy_build_timings["normalizer_s"] = normalizer_s
            self.last_duffy_build_timings["total_with_normalizer_s"] = (
                self.last_duffy_build_timings["total_s"] + normalizer_s
            )
        timings = self.last_duffy_build_timings or {}
        logger.info(
            "[duffy:done] mode=%s dim=%d kernel=%s entries=%s total=%.3fs quad=%.3fs invariant=%.3fs scatter=%.3fs normalizer=%.3fs",
            self.build_routing or ("batched" if use_batched else "scalar"),
            self.dim, kernel_name, timings.get("n_entries", "n/a"),
            float(timings.get("total_with_normalizer_s", timings.get("total_s", 0.0))),
            float(timings.get("quadrature_s", 0.0)), float(timings.get("invariant_info_s", 0.0)),
            float(timings.get("scatter_s", 0.0)), float(timings.get("normalizer_s", 0.0)),
        )
        if self.pb is not None:
            self.pb.finished()
        return return_value

    # }}} End build table via DuffyRadial

    # {{{ build table (driver)

    def build_table(
        self,
        cl_ctx=None,
        queue=None,
        build_config=None,
        kernel_extra_kwargs=None,
        **kwargs,
    ):
        """Fill in this table, by way of the Duffy radial builder.

        The entry point the table manager calls.  Which Duffy path actually
        runs -- and, when the batched one gives way to the scalar one, why --
        is decided a level down in :meth:`build_table_via_duffy_radial` and
        recorded on the table as ``build_routing`` and
        ``build_fallback_reason``.
        """
        logger.info("[duffy] build_table invoked")
        self.build_table_via_duffy_radial(
            queue=queue,
            cl_ctx=cl_ctx,
            build_config=build_config,
            kernel_extra_kwargs=kernel_extra_kwargs,
            **kwargs,
        )

    # }}} End build table (driver)

    # {{{ build kernel exterior normalizer table

    def build_kernel_exterior_normalizer_table(
        self, cl_ctx=None, queue=None, *, config=None, **kwargs
    ):
        """Populate the exterior correction at this table's quadrature nodes.

        Pass a :class:`volumential.kernels.free_space.FractionalLaplacianExterior`.
        An existing fractional kernel carrying its order in ``s`` is also
        accepted. The calculation runs on the host in dimensions 1, 2 and 3.
        """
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
        self.kernel_exterior_normalizers[:] = config.on_box(
            self.q_points, self.source_box_extent
        )

    # }}} End kernel exterior normalizer table


# }}} End table data structure

# vim: foldmethod=marker:filetype=pyopencl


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
        for out_knl in target_kernels:
            kname = repr(out_knl)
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
    kname0 = repr(target_kernels[0])
    root_extent = near_field_table[kname0][0].source_box_extent
    starting_level = int(np.round(np.log(tree.root_extent / root_extent) / np.log(2)))
    is_multi_level_scalar = not isinstance(n_tables, dict) and n_tables > 1

    for out_knl in target_kernels:
        kname = repr(out_knl)
        tables = near_field_table[kname]
        for lev, table in enumerate(tables):
            assert table.quad_order == quad_order
            if not table.is_built:
                raise RuntimeError(
                    "Near field interaction table needs to be built prior to being used"
                )
            table_root_extent = table.source_box_extent * 2**lev
            assert abs(root_extent - table_root_extent) < 1e-15
            if is_multi_level_scalar and not (
                abs(
                    int(tree.root_extent / table_root_extent) * table_root_extent
                    - tree.root_extent
                )
                < 1e-15
            ):
                raise RuntimeError(
                    "Incompatible list of tables: the source_box_extent of the root "
                    "table must divide the bounding box's extent by an integer."
                )

        if is_multi_level_scalar and not tree.nlevels <= len(tables) + starting_level:
            raise RuntimeError(
                "Insufficient list of tables: the finest level mesh cells at level "
                f"{tree.nlevels} are not covered."
            )

    return root_extent, starting_level


def _has_entries(table, entry_ids) -> bool:
    if hasattr(table, "has_entry_data_for_full_indices"):
        return bool(table.has_entry_data_for_full_indices(entry_ids))
    return bool(np.all(np.isfinite(table.data[entry_ids])))


def _pack_level_tables(
    table_levels, layout_entry_ids, layout_entry_scales, table_value_dtype
):
    """Verify availability across levels and stack table values + normalizers."""
    used_mask = layout_entry_ids >= 0
    used_ids = layout_entry_ids[used_mask]
    used_scales = layout_entry_scales[used_mask]
    if len(used_ids) == 0:
        raise RuntimeError("near-field reconstruction layout contains no entries")
    if not _has_entries(table_levels[0], used_ids):
        raise RuntimeError("near-field reconstruction layout references missing data")
    for table in table_levels[1:]:
        if not _has_entries(table, used_ids):
            raise RuntimeError(
                "near-field levels disagree on reconstruction layout availability"
            )

    table0 = table_levels[0]
    n_lev = len(table_levels)
    table_data = np.zeros((n_lev, len(layout_entry_ids)), dtype=table_value_dtype)
    mode_nmlz = np.zeros(
        (n_lev, len(table0.mode_normalizers)), dtype=table0.mode_normalizers.dtype
    )
    ext_nmlz = np.zeros(
        (n_lev, len(table0.kernel_exterior_normalizers)),
        dtype=table0.kernel_exterior_normalizers.dtype,
    )
    for lev, table in enumerate(table_levels):
        vals = (
            table.get_entry_data_for_full_indices(used_ids)
            if hasattr(table, "get_entry_data_for_full_indices")
            else table.data[used_ids]
        )
        table_data[lev, used_mask] = vals * used_scales
        mode_nmlz[lev, :] = table.mode_normalizers
        ext_nmlz[lev, :] = table.kernel_exterior_normalizers
    return table_data, mode_nmlz, ext_nmlz


def _table_data_fingerprint(arr, sample_bytes=4096) -> tuple:
    """Cheap content fingerprint of a table array, for cache keys.

    Hashes only the first and last *sample_bytes* so that keying a device
    upload on it stays cheap for large tables.
    """
    narr = np.asarray(arr)
    nbytes = int(narr.nbytes)
    if nbytes == 0:
        return (str(narr.dtype), tuple(int(s) for s in narr.shape), 0, "")

    raw = narr.view(np.uint8).reshape(-1)
    if nbytes <= 2 * sample_bytes:
        sample = bytes(raw)
    else:
        sample = bytes(raw[:sample_bytes]) + bytes(raw[-sample_bytes:])

    digest = hashlib.sha256(sample).hexdigest()
    return (str(narr.dtype), tuple(int(s) for s in narr.shape), nbytes, digest)


def _prepare_table_data_and_entry_map(table_levels):
    """Combine per-level near-field tables into flat host arrays.

    :returns: ``(table_data, mode_nmlz, exterior_mode_nmlz, entry_ids,
        entry_scales, reconstruction_info)``, where the first three are
        ``(n_levels, ...)`` arrays and *reconstruction_info* describes how the
        near-field kernel is to expand the stored representatives back into
        full table entries.
    """
    if not table_levels:
        raise ValueError("table_levels cannot be empty")

    table0 = table_levels[0]
    if hasattr(table0, "n_cases") and hasattr(table0, "n_pairs"):
        n_full_entries = int(table0.n_cases * table0.n_pairs)
    else:
        n_full_entries = len(table0.data)

    reduced_flags = [
        bool(getattr(table, "table_data_is_symmetry_reduced", False))
        for table in table_levels
    ]
    if any(flag != reduced_flags[0] for flag in reduced_flags[1:]):
        raise RuntimeError("mixed full/reduced near-field table storage across levels")

    if hasattr(table0, "dtype"):
        table_value_dtype = np.dtype(table0.dtype)
    elif hasattr(table0, "get_reduced_table_data"):
        _, table0_values = table0.get_reduced_table_data()
        table_value_dtype = np.asarray(table0_values).dtype
    else:
        table_value_dtype = np.asarray(table0.data).dtype

    if reduced_flags[0]:
        fast_reconstruction_info = _build_fast_scalar_arithmetic_orbit_reconstruction(
            table0
        )
        if fast_reconstruction_info is not None:
            layout_entry_ids = np.asarray(
                fast_reconstruction_info["layout_entry_ids"], dtype=np.int64
            )
            layout_entry_scales = np.asarray(
                fast_reconstruction_info["layout_entry_scales"], dtype=table_value_dtype
            )
            table_data_combined, mode_nmlz_combined, exterior_mode_nmlz_combined = (
                _pack_level_tables(
                    table_levels, layout_entry_ids, layout_entry_scales, table_value_dtype
                )
            )
            return (
                table_data_combined,
                mode_nmlz_combined,
                exterior_mode_nmlz_combined,
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=table_value_dtype),
                fast_reconstruction_info,
            )

        table_entry_scales = np.ones(n_full_entries, dtype=table_value_dtype)
        orbit_info = (
            table0._get_orbit_canonical_info()
            if hasattr(table0, "_get_orbit_canonical_info")
            else None
        )

        if orbit_info is not None and "canonical_entry_ids" in orbit_info:
            canonical_entry_ids = np.asarray(
                orbit_info["canonical_entry_ids"], dtype=np.int64
            )
            kept_entry_ids = np.asarray(orbit_info["entry_ids"], dtype=np.int64)
            if len(kept_entry_ids) == 0:
                raise RuntimeError("near-field table contains no canonical entries")
            if not _has_entries(table0, kept_entry_ids):
                raise RuntimeError(
                    "near-field table is missing finite values for canonical entries"
                )
            for table in table_levels[1:]:
                if not _has_entries(table, kept_entry_ids):
                    raise RuntimeError(
                        "near-field levels disagree on canonical entry availability"
                    )

            compact_ids = np.full(n_full_entries, -1, dtype=np.int32)
            compact_ids[kept_entry_ids] = np.arange(len(kept_entry_ids), dtype=np.int32)
            table_entry_ids = compact_ids[canonical_entry_ids]
            if "canonical_scales" in orbit_info:
                table_entry_scales = np.asarray(
                    orbit_info["canonical_scales"], dtype=table_value_dtype
                )
        else:
            if hasattr(table0, "get_reduced_table_data"):
                kept_entry_ids = np.asarray(
                    table0.get_reduced_table_data()[0], dtype=np.int64
                )
                finite_mask = None
            else:
                finite_mask = np.isfinite(table0.data)
                kept_entry_ids = np.flatnonzero(finite_mask).astype(np.int64)
            for table in table_levels[1:]:
                if hasattr(table, "get_reduced_table_data"):
                    level_matches = np.array_equal(
                        table.get_reduced_table_data()[0], kept_entry_ids
                    )
                else:
                    level_matches = np.array_equal(np.isfinite(table.data), finite_mask)
                if not level_matches:
                    raise RuntimeError(
                        "near-field levels disagree on symmetry-reduced entry ids"
                    )

            if len(kept_entry_ids) == 0:
                raise RuntimeError("near-field table contains no finite entries")

            table_entry_ids = np.full(n_full_entries, -1, dtype=np.int32)
            table_entry_ids[kept_entry_ids] = np.arange(
                len(kept_entry_ids), dtype=np.int32
            )
    else:
        for table in table_levels:
            if not np.all(np.isfinite(table.data)):
                raise RuntimeError("full near-field table contains non-finite entries")
        kept_entry_ids = np.arange(n_full_entries, dtype=np.int64)
        table_entry_ids = np.arange(n_full_entries, dtype=np.int32)
        table_entry_scales = np.ones(n_full_entries, dtype=table_value_dtype)

    reconstruction_info = _build_scalar_arithmetic_orbit_reconstruction(
        table0, table_entry_ids, table_entry_scales
    )
    if reconstruction_info is None:
        reconstruction_info = {
            "kind": "dense",
            "metadata_bytes": int(table_entry_ids.nbytes + table_entry_scales.nbytes),
        }

    layout_entry_ids = np.asarray(
        reconstruction_info.get("layout_entry_ids", kept_entry_ids), dtype=np.int64
    )
    layout_entry_scales = reconstruction_info.get("layout_entry_scales")
    layout_entry_scales = (
        np.ones(len(layout_entry_ids), dtype=table_value_dtype)
        if layout_entry_scales is None
        else np.asarray(layout_entry_scales, dtype=table_value_dtype)
    )
    if layout_entry_scales.shape != layout_entry_ids.shape:
        raise RuntimeError("reconstruction layout entry scales have incompatible shape")

    table_data_combined, mode_nmlz_combined, exterior_mode_nmlz_combined = (
        _pack_level_tables(
            table_levels, layout_entry_ids, layout_entry_scales, table_value_dtype
        )
    )

    return (
        table_data_combined,
        mode_nmlz_combined,
        exterior_mode_nmlz_combined,
        table_entry_ids,
        table_entry_scales,
        reconstruction_info,
    )


def _normalize_table_list(
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
) -> list[NearFieldInteractionTable]:
    """Normalize a single table or sequence of tables into a non-empty list."""
    if isinstance(near_field_table, NearFieldInteractionTable):
        return [near_field_table]
    tables = list(near_field_table)
    if not tables:
        raise ValueError("near_field_table cannot be empty")
    for tbl in tables:
        if not isinstance(tbl, NearFieldInteractionTable):
            raise TypeError(
                "near_field_table entries must be NearFieldInteractionTable instances, "
                f"got {type(tbl).__name__}"
            )
    return tables


def _unpack_raw_orbit_matrices(
    tables: list[NearFieldInteractionTable],
    eval_dtype: np.dtype,
):
    """Unpack canonical-orbit matrices from *tables* into host arrays."""
    from volumential.tables.list1 import build_grouped_orbit_matrices

    table0 = tables[0]
    distinct_numbers = {
        int(cvc) for vec in table0.interaction_case_vecs for cvc in vec
    }
    lo = min(distinct_numbers)
    hi = max(distinct_numbers)
    base = hi - lo + 1
    shift = -lo

    (
        table_data_combined,
        mode_nmlz_combined,
        exterior_mode_nmlz_combined,
        table_entry_ids,
        table_entry_scales,
        reconstruction_info,
    ) = _prepare_table_data_and_entry_map(tables)

    if table_data_combined.dtype != eval_dtype:
        table_data_combined = table_data_combined.astype(eval_dtype)
    if mode_nmlz_combined.dtype != eval_dtype:
        mode_nmlz_combined = mode_nmlz_combined.astype(eval_dtype)
    if exterior_mode_nmlz_combined.dtype != eval_dtype:
        exterior_mode_nmlz_combined = exterior_mode_nmlz_combined.astype(eval_dtype)

    symmetry_maps = None
    if reconstruction_info["kind"] == "dense":
        raw_sym = table0._get_online_symmetry_maps()
        mode_case_scale = raw_sym.get("mode_case_scale")
        if mode_case_scale is None:
            mode_case_scale = np.ones(
                (table0.n_q_points, table0.n_cases), dtype=eval_dtype
            )
        elif mode_case_scale.dtype != eval_dtype:
            mode_case_scale = mode_case_scale.astype(eval_dtype)
        if table_entry_scales.dtype != eval_dtype:
            table_entry_scales = table_entry_scales.astype(eval_dtype)
        symmetry_maps = {
            "mode_qpoint_map": np.asarray(raw_sym["mode_qpoint_map"], dtype=np.int32),
            "mode_case_map": np.asarray(raw_sym["mode_case_map"], dtype=np.int32),
            "mode_case_scale": np.asarray(mode_case_scale, dtype=eval_dtype),
        }

    return build_grouped_orbit_matrices(
        table0=table0,
        table_data_combined=table_data_combined,
        mode_nmlz_combined=mode_nmlz_combined,
        exterior_mode_nmlz_combined=exterior_mode_nmlz_combined,
        reconstruction_info=reconstruction_info,
        table_entry_ids=table_entry_ids,
        table_entry_scales=table_entry_scales,
        symmetry_maps=symmetry_maps,
        base=base,
        shift=shift,
    )


def _extract_table_kernel_provenance(
    table: NearFieldInteractionTable,
) -> tuple[str | None, dict[str, complex]]:
    """Extract ``(kernel_family, param_dict)`` provenance from *table*."""
    family: str | None = None
    params: dict[str, complex] = {}

    raw_params = getattr(table, "_table_kernel_parameters", None)
    if isinstance(raw_params, Mapping):
        for key, val in raw_params.items():
            params[str(key)] = complex(val)

    kfunc = getattr(table, "kernel_func", None)
    if kfunc is not None:
        kf_params = getattr(kfunc, "_parameter_values", None)
        if isinstance(kf_params, Mapping):
            for key, val in kf_params.items():
                params.setdefault(str(key), complex(val))

    # Resolve canonical family from the stored sumpy kernel object first so
    # arbitrary cache identifiers (e.g. "custom-laplace") never override it.
    sknl = getattr(table, "integral_knl", None)
    if sknl is None and kfunc is not None:
        sknl = getattr(kfunc, "_sumpy_knl", None)
    if sknl is not None:
        cname = type(sknl).__name__
        if cname.endswith("Kernel"):
            family = cname[: -len("Kernel")]
        else:
            family = cname

    # Fall back to the cache request tag only when no kernel object is present
    # and the tag itself is a recognized canonical kernel family name.
    if family is None:
        raw_tag = getattr(table, "_table_cache_request_kernel_type", None)
        if isinstance(raw_tag, str):
            tag_norm = raw_tag.strip()
            canonical_tags = {
                "laplace": "Laplace",
                "helmholtz": "Helmholtz",
                "yukawa": "Yukawa",
                "biharmonic": "Biharmonic",
                "stokeslet": "Stokeslet",
            }
            if tag_norm.lower() in canonical_tags:
                family = canonical_tags[tag_norm.lower()]

    return family, params

# vim: filetype=pyopencl:foldmethod=marker


class NearFieldPayloadCacheMixin:
    """Uploads and caches combined near-field table data on the device.

    Expects the host class to provide ``_nearfield_device_payload_cache`` (an
    :class:`collections.OrderedDict`) and
    ``_nearfield_device_payload_cache_max``.
    """

    def _init_nearfield_caches(self, list1_extra_kwargs=None):
        from collections import OrderedDict

        self.list1_extra_kwargs = dict(list1_extra_kwargs) if list1_extra_kwargs else {}
        self._table_layout_validation_cache = set()
        self._nearfield_device_payload_cache = OrderedDict()
        self._nearfield_device_payload_cache_max = 16

    def _get_cached_nearfield_payload(
        self,
        cache_key,
        queue,
        table0,
        near_field_tables,
        eval_dtype,
    ):
        if getattr(self, "potential_kind", 1) == 2:
            exterior_signature = []
            for table in near_field_tables:
                values = np.asarray(table.kernel_exterior_normalizers)
                if (values.shape != (table.n_q_points,) or not np.all(np.isfinite(values))
                        or np.any(values.imag != 0) or np.any(values.real <= 0)):
                    raise ValueError(
                        "fractional evaluation requires a positive exterior normalizer "
                        "at every target; call build_kernel_exterior_normalizer_table"
                    )

                exterior_signature.append((values.dtype.str, values.tobytes()))
            cache_key = (cache_key, tuple(exterior_signature))

        payload = self._nearfield_device_payload_cache.get(cache_key)
        if payload is not None:
            self._nearfield_device_payload_cache.move_to_end(cache_key)
            return payload

        distinct_numbers = set()
        for vec in table0.interaction_case_vecs:
            for cvc in vec:
                distinct_numbers.add(cvc)
        base = len(range(min(distinct_numbers), max(distinct_numbers) + 1))
        shift = -min(distinct_numbers)

        (
            table_data_combined,
            mode_nmlz_combined,
            exterior_mode_nmlz_combined,
            table_entry_ids,
            table_entry_scales,
            reconstruction_info,
        ) = _prepare_table_data_and_entry_map(near_field_tables)

        case_indices_dev = cl.array.to_device(queue, table0.case_indices)
        reconstruction_kind = reconstruction_info["kind"]
        dense_id_bytes = int(table_entry_ids.nbytes)
        dense_scale_bytes = int(table_entry_scales.size * np.dtype(eval_dtype).itemsize)

        if table_data_combined.dtype != eval_dtype:
            table_data_combined = table_data_combined.astype(eval_dtype)
        if mode_nmlz_combined.dtype != eval_dtype:
            mode_nmlz_combined = mode_nmlz_combined.astype(eval_dtype)
        if exterior_mode_nmlz_combined.dtype != eval_dtype:
            exterior_mode_nmlz_combined = exterior_mode_nmlz_combined.astype(eval_dtype)

        symmetry_maps = None
        if reconstruction_kind == "dense":
            symmetry_maps = table0._get_online_symmetry_maps()
            mode_qpoint_map_dev = cl.array.to_device(
                queue, symmetry_maps["mode_qpoint_map"]
            )
            mode_case_map_dev = cl.array.to_device(queue, symmetry_maps["mode_case_map"])
            mode_case_scale = symmetry_maps.get("mode_case_scale")
            if mode_case_scale is None:
                mode_case_scale = np.ones(
                    (table0.n_q_points, table0.n_cases),
                    dtype=np.int8,
                )
            if table_entry_scales.dtype != eval_dtype:
                table_entry_scales = table_entry_scales.astype(eval_dtype)
            if mode_case_scale.dtype != eval_dtype:
                mode_case_scale = mode_case_scale.astype(eval_dtype)
            symmetry_maps_host = {
                "mode_qpoint_map": np.asarray(symmetry_maps["mode_qpoint_map"], dtype=np.int32),
                "mode_case_map": np.asarray(symmetry_maps["mode_case_map"], dtype=np.int32),
                "mode_case_scale": np.asarray(mode_case_scale, dtype=eval_dtype),
            }
        else:
            symmetry_maps_host = None

        table_data_shapes = {
            "n_tables": len(near_field_tables),
            "quad_order": table0.quad_order,
            "n_q_points": table0.n_q_points,
            "n_cases": table0.n_cases,
            "n_table_entries": table_data_combined.shape[1],
            "reconstruction_kind": reconstruction_kind,
        }
        if reconstruction_kind in _ARITHMETIC_RECONSTRUCTION_KINDS:
            table_data_shapes.update(
                {
                    "n_arithmetic_case_orbits": int(
                        reconstruction_info["n_case_orbits"]
                    ),
                }
            )

        representative_entry_count = int(
            reconstruction_info.get(
                "representative_entry_count",
                table_data_combined.shape[1],
            )
        )
        reconstruction_diagnostics = {
            "kind": reconstruction_kind,
            "online_value_bytes": int(table_data_combined.nbytes),
            "representative_value_bytes": int(
                representative_entry_count
                * len(near_field_tables)
                * np.dtype(eval_dtype).itemsize
            ),
            "generated_reconstruction_metadata_bytes": int(
                reconstruction_info["metadata_bytes"]
            ),
            "normalizer_auxiliary_bytes": int(
                mode_nmlz_combined.nbytes + exterior_mode_nmlz_combined.nbytes
            ),
            "value_dense_block_equivalents": float(
                table_data_combined.shape[1] / table0.n_pairs
            ),
            "dense_entry_id_bytes": dense_id_bytes,
            "dense_entry_scale_bytes": dense_scale_bytes,
            "dense_metadata_bytes": int(dense_id_bytes + dense_scale_bytes),
            "generated_metadata_bytes": int(reconstruction_info["metadata_bytes"]),
            "generated_sign_correction_count": int(
                reconstruction_info.get("sign_correction_count", 0)
            ),
            "sign_convention_conflict_count": int(
                reconstruction_info.get("sign_convention_conflict_count", 0)
            ),
            "unused_arithmetic_layout_entries": int(
                reconstruction_info.get("unused_layout_entry_count", 0)
            ),
        }

        def _build_grouped_orbit_matrices():
            cached = payload.get("grouped_orbit_matrices")
            if cached is not None:
                return cached
            from volumential.tables.list1 import build_grouped_orbit_matrices

            orbit_data = build_grouped_orbit_matrices(
                table0,
                table_data_combined,
                mode_nmlz_combined,
                exterior_mode_nmlz_combined,
                reconstruction_info,
                table_entry_ids,
                table_entry_scales,
                symmetry_maps_host,
                base,
                shift,
            )
            payload["grouped_orbit_matrices"] = orbit_data
            return orbit_data

        payload = {
            "base": base,
            "shift": shift,
            "case_indices_dev": case_indices_dev,
            "table_data_dev": cl.array.to_device(queue, table_data_combined),
            "mode_nmlz_dev": cl.array.to_device(queue, mode_nmlz_combined),
            "exterior_mode_nmlz_dev": cl.array.to_device(
                queue, exterior_mode_nmlz_combined
            ),
            "table_data_shapes": table_data_shapes,
            "reconstruction_diagnostics": reconstruction_diagnostics,
            "get_grouped_orbit_matrices": _build_grouped_orbit_matrices,
        }

        if reconstruction_kind in _ARITHMETIC_RECONSTRUCTION_KINDS:
            payload.update(
                {
                    "arithmetic_case_orbit_ranks_dev": cl.array.to_device(
                        queue, reconstruction_info["case_orbit_ranks"]
                    ),
                    "arithmetic_case_axis_perm_dev": cl.array.to_device(
                        queue, reconstruction_info["case_axis_perm"]
                    ),
                    "arithmetic_case_axis_sign_dev": cl.array.to_device(
                        queue, reconstruction_info["case_axis_sign"]
                    ),
                    "arithmetic_case_axis_group_dev": cl.array.to_device(
                        queue, reconstruction_info["case_axis_group"]
                    ),
                    "arithmetic_case_value_offsets_dev": cl.array.to_device(
                        queue, reconstruction_info["case_value_offsets"]
                    ),
                    "arithmetic_axis_sign_power_dev": cl.array.to_device(
                        queue, reconstruction_info["axis_sign_power"]
                    ),
                    "arithmetic_axis_direction_signs_dev": cl.array.to_device(
                        queue, reconstruction_info["axis_direction_signs"]
                    ),
                    "arithmetic_direction_sign_axis": int(
                        reconstruction_info["direction_sign_axis"]
                    ),
                }
            )
        else:
            payload.update(
                {
                    "mode_qpoint_map_dev": mode_qpoint_map_dev,
                    "mode_case_map_dev": mode_case_map_dev,
                    "mode_case_scale_dev": cl.array.to_device(queue, mode_case_scale),
                    "table_entry_ids_dev": cl.array.to_device(queue, table_entry_ids),
                    "table_entry_scales_dev": cl.array.to_device(
                        queue, table_entry_scales
                    ),
                }
            )
        self._nearfield_device_payload_cache[cache_key] = payload
        while (
            len(self._nearfield_device_payload_cache)
            > self._nearfield_device_payload_cache_max
        ):
            self._nearfield_device_payload_cache.popitem(last=False)
        return payload

# vim: filetype=pyopencl:foldmethod=marker


# }}}


# {{{ Fractional Laplacian cell-constant table builder


EXTERNAL_TABLE_BUILD_METHOD = "ExternalAssembly"


def fractional_cell_constant_table(
    dim, s, source_box_extent, *, integration_order=24
):
    """Build the integral fractional-Laplacian table for cell-center constants.

    In the target cell the integrand ``u(x) - u(y)`` is identically zero.
    For each other source cell integrate the negative off-diagonal kernel;
    the positive term proportional to ``u(x)`` comes from its target-cell exterior.
    """
    from math import gamma, pi

    from pymbolic.primitives import make_sym_vector

    from volumential.kernels.free_space import (
        FractionalLaplacianExterior,
        _FractionalOffDiagonalKernel,
    )

    config = FractionalLaplacianExterior(s)
    if dim not in (1, 2, 3):
        raise ValueError("fractional cell tables require dimension 1, 2, or 3")
    if not np.isfinite(source_box_extent) or source_box_extent <= 0:
        raise ValueError("source box extent must be positive and finite")
    if not isinstance(integration_order, int) or integration_order < 2:
        raise ValueError("integration_order must be an integer of at least 2")
    constant = 4**s * s * gamma(dim / 2 + s) / (pi ** (dim / 2) * gamma(1 - s))
    d = make_sym_vector("d", dim)
    power = -(dim + 2 * s) / 2
    kernel = _FractionalOffDiagonalKernel(dim, sum(x * x for x in d) ** power, -constant)
    center = np.full((1, dim), source_box_extent / 2.0)
    table = NearFieldInteractionTable(
        1,
        dim=dim,
        sumpy_kernel=kernel,
        source_box_extent=source_box_extent,
        precomputed_q_points=center,
        progress_bar=False,
    )
    nodes, weights = np.polynomial.legendre.leggauss(integration_order)
    coords = np.stack(
        np.meshgrid(*[(nodes + 1) / 2] * dim, indexing="ij"), axis=-1
    ).reshape(-1, dim)
    quad_weights = np.prod(
        np.meshgrid(*[weights / 2] * dim, indexing="ij"), axis=0
    ).ravel()
    data = np.zeros(table.n_cases)
    for case, vec in enumerate(table.interaction_case_vecs):
        if any(vec):
            target = 0.5 + np.asarray(vec) / 4.0
            distance2 = np.sum((target - coords) ** 2, axis=1)
            data[case] = (
                -constant
                * source_box_extent ** (-2 * s)
                * (quad_weights @ distance2**power)
            )
    table.data = data
    table.mode_normalizers[:] = source_box_extent**dim
    table.build_kernel_exterior_normalizer_table(config=config)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    table.is_built = True
    return table


# }}}
