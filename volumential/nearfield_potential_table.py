# SPDX-License-Identifier: MIT
"""Near-field interaction table construction and hyperoctahedral orbit symmetry."""

import cmath
import logging
import numbers
import os
import time
import warnings
from dataclasses import dataclass

import numpy as np

import loopy as lp
import pyopencl as cl
from pyopencl.tools import context_dependent_memoize
from pytools import memoize_method

import volumential.list1_gallery as gallery
import volumential.singular_integral_2d as squad
from volumential.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d,
)
from volumential.orbit_arithmetic import (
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
    constant regardless of how the upstream mappers happen to shape the
    expression tree, which is what
    ``NearFieldInteractionTable._rewrite_complex_exponentials`` needs in
    order to see (and split) an imaginary constant instead of an opaque node.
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

    from volumential.free_space_kernels import _Component

    if isinstance(kernel, _Component):
        axes = kernel.tensor_axes
        return (
            lambda signs, perm: all(perm[i] == i for i in axes),
            lambda signs, perm: int(np.prod([signs[i] for i in axes])),
        )

    if cls_name == "AxisTargetDerivative" and hasattr(kernel, "inner_kernel"):
        axis = int(kernel.axis)
        inner_constraint, inner_sign = _kernel_symmetry_meta(kernel.inner_kernel)

        def constraint(sign_tuple, perm_tuple):
            return perm_tuple[axis] == axis and inner_constraint(sign_tuple, perm_tuple)

        def sign_eval(sign_tuple, perm_tuple):
            return int(sign_tuple[axis]) * int(inner_sign(sign_tuple, perm_tuple))

        return constraint, sign_eval

    if cls_name == "AxisSourceDerivative" and hasattr(kernel, "inner_kernel"):
        axis = int(kernel.axis)
        inner_constraint, inner_sign = _kernel_symmetry_meta(kernel.inner_kernel)

        def constraint(sign_tuple, perm_tuple):
            return perm_tuple[axis] == axis and inner_constraint(sign_tuple, perm_tuple)

        def sign_eval(sign_tuple, perm_tuple):
            return int(sign_tuple[axis]) * int(inner_sign(sign_tuple, perm_tuple))

        return constraint, sign_eval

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
    rule and its order, the regular (angular/tensor) order, the mpmath working
    precision, and the optional auto-tuning of the two orders.  It is frozen,
    so it can be recorded verbatim in a table's provenance.
    """

    radial_rule: str = "tanh-sinh-fast"
    regular_quad_order: object = 20
    radial_quad_order: object = 61
    mp_dps: int = 50
    auto_tune_orders: bool = False
    auto_tune_samples: int = 5
    auto_tune_floor_factor: float = 8.0
    auto_tune_candidates: object = None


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


def constant_one(x, y=None, z=None):
    """The constant function one, broadcast to the shape of *x*."""
    return np.ones(np.array(x).shape)


def _is_auto_quad_order(value):
    return value is None or (isinstance(value, str) and value.strip().lower() == "auto")


# {{{ kernel function getters


def get_laplace(dim):
    r"""The free-space Laplace kernel as a plain callable of its components.

    2D only: :math:`-\log r / (2\pi)`, evaluated from the Cartesian
    components of the displacement so that it can be handed to the table
    builder as an ordinary Python function.
    """
    if dim != 2:
        raise NotImplementedError(
            "Kernel function Laplace" + str(dim) + "D not implemented."
        )
    else:

        def laplace(x, y):
            return -0.25 * np.log(np.array(x) ** 2 + np.array(y) ** 2) / np.pi

        return laplace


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
        if kwargs.get("inverse_droste"):
            raise ValueError("inverse_droste is unsupported; supply a regularized interior table and call build_kernel_exterior_normalizer_table")
        self.quad_order = quad_order
        self.dim = dim
        self.dtype = dtype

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

        if dim == 1:
            self.kernel_func = kernel_func
            self.kernel_type = kernel_type
            self.integral_knl = sumpy_kernel

        elif dim == 2:
            # Constant kernel can be used for fun/testing
            if kernel_func is None and sumpy_kernel is None:
                kernel_func = constant_one
                kernel_type = "const"

            # Kernel function differs from OpenCL's kernels
            self.kernel_func = kernel_func
            self.kernel_type = kernel_type
            self.integral_knl = sumpy_kernel

        elif dim == 3:
            self.kernel_func = kernel_func
            self.kernel_type = kernel_type
            self.integral_knl = sumpy_kernel

        else:
            raise NotImplementedError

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
        """Split a flat basis-mode index into one index per axis.

        The flattening is row-major over ``quad_order`` nodes per axis and has
        to agree with the mesh generator's node ordering.
        """
        # NOTE: these two lines should be changed
        # in accordance with the mesh generator
        # to get correct xi (1d grid)
        if self.dim == 1:
            idx = [mode_index]
        elif self.dim == 2:
            idx = [mode_index // self.quad_order, mode_index % self.quad_order]
        elif self.dim == 3:
            idx = [
                mode_index // (self.quad_order**2),
                mode_index % (self.quad_order**2) // self.quad_order,
                mode_index % (self.quad_order**2) % self.quad_order,
            ]
        return idx

    def get_template_mode(self, mode_index):
        """The *mode_index*-th basis mode of the template box, as a callable.

        Template modes are defined on an l_infty circle.
        """
        assert mode_index >= 0 and mode_index < self.n_q_points
        idx = self.unwrap_mode_index(mode_index)

        if self.quad_order == 1:

            def mode(*coords):
                assert len(coords) == self.dim
                bcoords = np.broadcast_arrays(*(np.asarray(coord) for coord in coords))
                is_scalar = all(coord.ndim == 0 for coord in bcoords)
                fvals = np.ones(bcoords[0].shape, dtype=self.dtype)
                if is_scalar and fvals.size == 1:
                    return fvals.item()
                return fvals

            return mode

        xi = (
            np.array([p[self.dim - 1] for p in self.q_points[: self.quad_order]])
            / self.source_box_extent
        )
        assert len(xi) == self.quad_order

        bary_w = barycentric_lagrange_weights(xi)

        def mode(*coords):
            assert len(coords) == self.dim
            coords0 = np.asarray(coords[0])
            is_scalar = all(np.asarray(coord).ndim == 0 for coord in coords)
            fvals = np.ones(coords0.shape, dtype=self.dtype)
            for d, coord in zip(range(self.dim), coords):
                val = evaluate_lagrange_basis_1d(xi, idx[d], coord, weights=bary_w)
                fvals = np.multiply(fvals, val)
            if is_scalar and fvals.size == 1:
                return fvals.item()
            return fvals

        return mode

    def get_mode(self, mode_index):
        """
        normal modes are defined on the source box
        """
        assert mode_index >= 0 and mode_index < self.n_q_points

        idx = self.unwrap_mode_index(mode_index)

        if self.quad_order == 1:

            def mode(*coords):
                assert len(coords) == self.dim
                bcoords = np.broadcast_arrays(*(np.asarray(coord) for coord in coords))
                is_scalar = all(coord.ndim == 0 for coord in bcoords)
                fvals = np.ones(bcoords[0].shape, dtype=self.dtype)
                if is_scalar and fvals.size == 1:
                    return fvals.item()
                return fvals

            return mode

        xi = np.array([p[self.dim - 1] for p in self.q_points[: self.quad_order]])
        assert len(xi) == self.quad_order

        bary_w = barycentric_lagrange_weights(xi)

        def _to_source_box_coords(coord):
            coord = np.asarray(coord)
            remapped = 0.5 * (coord + self.source_box_extent)
            return np.where(
                np.logical_or(coord < 0, coord > self.source_box_extent),
                remapped,
                coord,
            )

        def mode(*coords):
            assert len(coords) == self.dim
            coords0 = _to_source_box_coords(coords[0])
            is_scalar = all(np.asarray(coord).ndim == 0 for coord in coords)
            fvals = np.ones(coords0.shape, dtype=self.dtype)
            for d, coord in zip(range(self.dim), coords):
                val = evaluate_lagrange_basis_1d(
                    xi,
                    idx[d],
                    _to_source_box_coords(coord),
                    weights=bary_w,
                )
                fvals = np.multiply(fvals, val)
            if is_scalar and fvals.size == 1:
                return fvals.item()
            return fvals

        return mode

    # }}} End basis modes in the template box

    # {{{ build table via transform

    def find_target_point(self, target_point_index, case_index):
        """Apply proper transforms to find the target point's coordinate.

        Only translations and scalings are allowed in this step, avoiding the
        indices of quad points to be messed up.
        """
        assert target_point_index >= 0 and target_point_index < self.n_q_points

        # rescale to source box with size 1x1
        vec = (
            np.array(self.interaction_case_vecs[case_index])
            / 4.0
            * self.source_box_extent
        )

        # A position, so in the geometry dtype: in a complex table's dtype the
        # target, and every quadrature node mapped around it, came out
        # complex, and each was cast back to real behind a ComplexWarning.
        new_cntr = (
            np.ones(self.dim, dtype=self._get_geom_dtype())
            * 0.5
            * self.source_box_extent
            + vec
        )

        if int(max(abs(np.array(self.interaction_case_vecs[case_index])))) == 0:
            new_size = 1
        else:
            new_size = (
                max([abs(cvc) - 2 for cvc in self.interaction_case_vecs[case_index]])
                / 2
            )

        # print(vec, new_cntr, new_size)

        return new_cntr + new_size * (self.q_points[target_point_index] - self.center)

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
        use_target_minus_source = _kernel_uses_target_minus_source_displacement(
            self.integral_knl
        )

        def integrand(x, y):
            if use_target_minus_source:
                shifted0 = target_point[0] - x
                shifted1 = target_point[1] - y
            else:
                shifted0 = x - target_point[0]
                shifted1 = y - target_point[1]
            return source_mode(x, y) * kernel_func(shifted0, shifted1)

        if self.dim == 2:
            integral, error = squad.box_quad_duffy_radial(
                func=integrand,
                a=0,
                b=self.source_box_extent,
                c=0,
                d=self.source_box_extent,
                singular_point=target_point,
                args=(),
                radial_rule=radial_rule,
                deg_theta=deg_theta,
                radial_quad_order=radial_quad_order,
                mp_dps=mp_dps,
            )
        else:

            def integrand_nd(*coords):
                source_val = source_mode(*coords)
                if use_target_minus_source:
                    shifted = [target_point[i] - coords[i] for i in range(self.dim)]
                else:
                    shifted = [coords[i] - target_point[i] for i in range(self.dim)]
                return source_val * kernel_func(*shifted)

            bounds = [(0.0, self.source_box_extent) for _ in range(self.dim)]
            integral, error = squad.box_quad_duffy_radial_nd(
                func=integrand_nd,
                bounds=bounds,
                singular_point=target_point,
                args=(),
                radial_rule=radial_rule,
                deg_regular=deg_theta,
                radial_quad_order=radial_quad_order,
                mp_dps=mp_dps,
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

    @staticmethod
    def _signed_uf_find(parent, rel, idx):
        # Iterative signed-find with path compression.
        node = int(idx)
        total = 1
        path_nodes = []
        path_rels = []

        while True:
            parent_node = int(parent[node])
            if parent_node == node:
                root = node
                break
            step_rel = int(rel[node])
            path_nodes.append(node)
            path_rels.append(step_rel)
            total *= step_rel
            node = parent_node

        suffix = 1
        for i in range(len(path_nodes) - 1, -1, -1):
            suffix *= path_rels[i]
            path_node = path_nodes[i]
            parent[path_node] = root
            rel[path_node] = suffix

        return root, int(total)

    @classmethod
    def _signed_uf_union(cls, parent, rank, rel, ia, ib, sign_b_over_a):
        root_a, wa = cls._signed_uf_find(parent, rel, ia)
        root_b, wb = cls._signed_uf_find(parent, rel, ib)

        if root_a == root_b:
            return

        if rank[root_a] < rank[root_b]:
            # value[root_a] = t * value[root_b]
            t = int(wb * sign_b_over_a / wa)
            parent[root_a] = root_b
            rel[root_a] = t
        elif rank[root_a] > rank[root_b]:
            # value[root_b] = t * value[root_a]
            t = int(wa / (sign_b_over_a * wb))
            parent[root_b] = root_a
            rel[root_b] = t
        else:
            t = int(wa / (sign_b_over_a * wb))
            parent[root_b] = root_a
            rel[root_b] = t
            rank[root_a] += 1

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
        mode_qpoint_map = np.empty((self.n_q_points, self.n_q_points), dtype=np.int32)
        mode_case_map = np.empty((self.n_q_points, self.n_cases), dtype=np.int32)
        mode_case_scale = np.empty((self.n_q_points, self.n_cases), dtype=np.int8)

        reconstruction_maps = self._get_orbit_reconstruction_maps_cached(
            symmetry_source_direction_key
        )
        transform_qpoint_map = reconstruction_maps["transform_qpoint_map"]
        transform_case_map = reconstruction_maps["transform_case_map"]
        transform_signs = reconstruction_maps["transform_signs"]
        transform_signatures = reconstruction_maps["transform_signatures"]

        for source_mode_index in range(self.n_q_points):
            best_score = None
            best_mode_map = None
            best_case_map = None
            best_sign = np.int8(1)

            for itransform in range(len(transform_signs)):
                transform_mode_map = transform_qpoint_map[itransform]
                transform_case_map_i = transform_case_map[itransform]
                transform_sign = np.int8(transform_signs[itransform])
                sign_tuple, perm_tuple = transform_signatures[itransform]
                mapped_source_mode = int(transform_mode_map[source_mode_index])
                score = (
                    mapped_source_mode,
                    0 if int(transform_sign) > 0 else 1,
                    perm_tuple,
                    tuple(0 if val > 0 else 1 for val in sign_tuple),
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best_mode_map = transform_mode_map
                    best_case_map = transform_case_map_i
                    best_sign = transform_sign

            if best_mode_map is None or best_case_map is None:
                raise RuntimeError("failed to select online symmetry transform")

            mode_qpoint_map[source_mode_index, :] = best_mode_map
            mode_case_map[source_mode_index, :] = best_case_map
            mode_case_scale[source_mode_index, :] = best_sign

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

        parent = np.arange(n_entries, dtype=np.int64)
        rank = np.zeros(n_entries, dtype=np.int8)
        rel = np.ones(n_entries, dtype=np.int8)

        reconstruction_maps = self._get_orbit_reconstruction_maps()
        mode_maps = reconstruction_maps["transform_qpoint_map"]
        case_maps = reconstruction_maps["transform_case_map"]
        transform_signs = reconstruction_maps["transform_signs"]

        for mode_map, case_map, transform_sign in zip(
            mode_maps, case_maps, transform_signs
        ):
            for case_id in range(self.n_cases):
                case_id_sym = int(case_map[case_id])
                base = np.int64(case_id) * n_pairs_i64
                base_sym = np.int64(case_id_sym) * n_pairs_i64
                for source_mode_id in range(self.n_q_points):
                    source_mode_id_sym = int(mode_map[source_mode_id])
                    row = base + np.int64(source_mode_id) * n_q_points_i64
                    row_sym = base_sym + np.int64(source_mode_id_sym) * n_q_points_i64
                    for target_mode_id in range(self.n_q_points):
                        target_mode_id_sym = int(mode_map[target_mode_id])
                        ia = int(row + np.int64(target_mode_id))
                        ib = int(row_sym + np.int64(target_mode_id_sym))
                        self._signed_uf_union(
                            parent,
                            rank,
                            rel,
                            ia,
                            ib,
                            transform_sign,
                        )

        canonical_entry_ids = np.empty(n_entries, dtype=np.int64)
        weights_to_root = np.empty(n_entries, dtype=np.int8)
        for entry_id in range(n_entries):
            root, w = self._signed_uf_find(parent, rel, entry_id)
            canonical_entry_ids[entry_id] = root
            weights_to_root[entry_id] = np.int8(w)

        _, first_idx, inv = np.unique(
            canonical_entry_ids, return_index=True, return_inverse=True
        )
        rep_per_root = first_idx.astype(np.int64)
        rep_w_per_root = weights_to_root[rep_per_root]
        canonical_entry_ids = rep_per_root[inv]
        canonical_scales = (
            weights_to_root.astype(np.int16) * rep_w_per_root[inv].astype(np.int16)
        ).astype(self.dtype)
        invariant_entry_ids = np.sort(rep_per_root)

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
        if self.integral_knl is None:
            return False

        # The batched builder is preferred for every supported kernel.  The
        # historical 2D Yukawa gate (scalar-only routing) was removed after a
        # matched-order comparison against a converged scalar reference:
        # batched K0 quadrature at 80/320 agrees with the scalar 80/320
        # reference to 4.3e-12 (the scalar rule's own floor) and is already
        # converged there (identical at 128/480), while at default orders the
        # batched rule is roughly six orders more accurate than the scalar
        # rule at the same orders.  Environments where batched compilation
        # fails still fall back to the scalar builder at the call site.
        return True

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

    def _get_fused_duffy_expr_maps(self):
        if self.integral_knl is None:
            return []

        if not self._has_directional_source_wrapper():
            return [self.integral_knl.get_code_transformer()]

        base_kernel = self.integral_knl
        get_base_kernel = getattr(self.integral_knl, "get_base_kernel", None)
        if callable(get_base_kernel):
            try:
                base_kernel = get_base_kernel()
            except Exception:
                base_kernel = self.integral_knl

        get_transform = getattr(base_kernel, "get_code_transformer", None)
        return [get_transform()] if callable(get_transform) else []

    def _prepare_loopy_kernel_for_integral_kernel(self, loopy_knl):
        """Apply kernel-specific loopy callable registrations if needed."""
        if self.integral_knl is None:
            return loopy_knl

        prepare_kernel = self.integral_knl
        if self._has_directional_source_wrapper():
            get_base_kernel = getattr(self.integral_knl, "get_base_kernel", None)
            if callable(get_base_kernel):
                try:
                    prepare_kernel = get_base_kernel()
                except Exception:
                    prepare_kernel = self.integral_knl

        prepare = getattr(prepare_kernel, "prepare_loopy_kernel", None)
        if prepare is None:
            return loopy_knl

        return prepare(loopy_knl)

    def _extract_integral_kernel_runtime_kwargs(self, kwargs):
        if self.integral_knl is None:
            return {}

        get_args = getattr(self.integral_knl, "get_args", None)
        if get_args is None:
            return {}

        kernel_kwargs = {}
        required_names = []
        for kernel_arg in get_args():
            loopy_arg = getattr(kernel_arg, "loopy_arg", None)
            name = getattr(loopy_arg, "name", None)
            if not name:
                continue

            required_names.append(name)

            if name in kwargs:
                value = kwargs[name]
                if value is None:
                    raise TypeError(
                        "Invalid kernel parameter value for DuffyRadial table "
                        f"build: {name}=None"
                    )
                if not isinstance(value, numbers.Number):
                    raise TypeError(
                        "Invalid kernel parameter value for DuffyRadial table "
                        f"build: {name}={value!r} (expected numeric scalar)"
                    )
                if not np.isfinite(value):
                    raise TypeError(
                        "Invalid kernel parameter value for DuffyRadial table "
                        f"build: {name}={value!r} (expected finite numeric scalar)"
                    )

                kernel_kwargs[name] = value

        def _coerce_real_direction_component(name, value):
            if value is None:
                raise TypeError(
                    "Invalid directional source parameter value for DuffyRadial "
                    f"table build: {name}=None"
                )

            if isinstance(value, np.ndarray):
                flat = np.asarray(value).ravel()
                if flat.size != 1:
                    raise TypeError(
                        "Invalid directional source parameter value for DuffyRadial "
                        f"table build: {name} has {flat.size} entries (expected scalar)"
                    )
                value = flat[0]

            if not isinstance(value, numbers.Number):
                raise TypeError(
                    "Invalid directional source parameter value for DuffyRadial "
                    f"table build: {name}={value!r} (expected numeric scalar)"
                )

            value_c = np.complex128(value)
            if not np.isfinite(value_c):
                raise TypeError(
                    "Invalid directional source parameter value for DuffyRadial "
                    f"table build: {name}={value!r} (expected finite scalar)"
                )

            if not np.isclose(np.imag(value_c), 0.0):
                raise TypeError(
                    "Invalid directional source parameter value for DuffyRadial "
                    f"table build: {name}={value!r} (expected real scalar)"
                )

            return float(np.real(value_c))

        for dir_vec_name in self._directional_source_names():
            component_names = [f"{dir_vec_name}{iaxis}" for iaxis in range(self.dim)]
            has_vector = dir_vec_name in kwargs
            has_components = [name in kwargs for name in component_names]

            if has_vector and any(has_components):
                raise TypeError(
                    "Directional source parameters for DuffyRadial table build "
                    f"are ambiguous for {dir_vec_name!r}; provide either {dir_vec_name!r} "
                    "or component-wise entries, not both"
                )

            if has_vector:
                raw_vec = np.asarray(kwargs[dir_vec_name])
                if np.iscomplexobj(raw_vec):
                    imag = np.imag(np.asarray(raw_vec, dtype=np.complex128)).ravel()
                    if imag.size and not np.all(np.isclose(imag, 0.0)):
                        raise TypeError(
                            "Invalid directional source parameter value for DuffyRadial "
                            f"table build: {dir_vec_name!r} must be real"
                        )
                    raw_vec = np.real(raw_vec)

                vec = np.asarray(raw_vec, dtype=np.float64).ravel()
                if vec.size != self.dim:
                    raise ValueError(
                        "Invalid directional source parameter value for DuffyRadial "
                        f"table build: {dir_vec_name!r} must have length {self.dim}, "
                        f"got {vec.size}"
                    )
                if not np.all(np.isfinite(vec)):
                    raise TypeError(
                        "Invalid directional source parameter value for DuffyRadial "
                        f"table build: {dir_vec_name!r} must contain finite values"
                    )
                for iaxis, comp_name in enumerate(component_names):
                    kernel_kwargs[comp_name] = float(vec[iaxis])
                continue

            if all(has_components):
                for comp_name in component_names:
                    kernel_kwargs[comp_name] = _coerce_real_direction_component(
                        comp_name,
                        kwargs[comp_name],
                    )
                continue

            if any(has_components):
                missing_components = [
                    name
                    for has_name, name in zip(has_components, component_names)
                    if not has_name
                ]
                missing_list = ", ".join(missing_components)
                raise ValueError(
                    "Missing directional source parameter value(s) for DuffyRadial "
                    f"table build: {missing_list}"
                )

            missing_list = ", ".join(component_names)
            raise ValueError(
                "Missing directional source parameter value(s) for DuffyRadial "
                f"table build: {missing_list}"
            )

        missing = [name for name in required_names if name not in kernel_kwargs]
        if missing:
            missing_list = ", ".join(sorted(missing))
            raise ValueError(
                "Missing required kernel parameter value(s) for DuffyRadial "
                f"table build: {missing_list}"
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
        quad_inames = frozenset(["ientry", "inode"])
        quad_kernel_insns = []
        for insn in loopy_insns:
            predicates = getattr(insn, "predicates", frozenset())
            quad_kernel_insns.append(
                insn.copy(
                    within_inames=insn.within_inames | quad_inames,
                    predicates=frozenset(predicates) | frozenset(["active"]),
                )
            )
        scaling_assignment = lp.Assignment(
            id=None,
            assignee="knl_scaling",
            expression=kernel_global_scaling_const_to_pymbolic(self.integral_knl),
            temp_var_type=lp.Optional(),
            within_inames=frozenset(["ientry", "inode"]),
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
            if component_name in kernel_arg_names:
                continue
            kernel_arg_names.add(component_name)
            kernel_arg_types.append(lp.ValueArg(component_name, geom_dtype))

        setup_lines = ["<> active = 1"]
        len_terms = []
        dist_terms = []
        basis_terms = []
        use_target_minus_source = _kernel_uses_target_minus_source_displacement(
            self.integral_knl
        )
        interp_eps = 8 * np.finfo(np.dtype(geom_dtype)).eps
        for iaxis in range(self.dim):
            len_name = f"len{iaxis}"
            q_name = f"q{iaxis}"
            den_name = f"den{iaxis}"
            basis_name = f"basis{iaxis}"
            d_name = f"d{iaxis}"
            pos_name = f"len_pos{iaxis}"
            tol_name = f"interp_tol{iaxis}"
            hit_mode_name = f"hit_mode{iaxis}"
            hit_any_name = f"hit_any{iaxis}"
            num_name = f"num{iaxis}"
            if use_target_minus_source:
                dist_expr = f"target_points[{iaxis}, ientry] - {q_name}"
            else:
                dist_expr = f"{q_name} - target_points[{iaxis}, ientry]"
            setup_lines.extend(
                [
                    f"<> {len_name} = (decomposition_targets[{iaxis}, ientry] if node_sign[{iaxis}, inode] < 0 else source_box_extent - decomposition_targets[{iaxis}, ientry])",
                    f"<> {pos_name} = ({len_name} > 0)",
                    f"active = active and {pos_name}",
                    f"<> {q_name} = decomposition_targets[{iaxis}, ientry] + node_sign[{iaxis}, inode] * {len_name} * node_u[{iaxis}, inode]",
                    f"<> {d_name} = ({dist_expr} if {pos_name} else 1)",
                ]
            )
            if self.quad_order == 1:
                setup_lines.append(f"<> {basis_name} = 1")
            else:
                setup_lines.extend(
                    [
                        f"<> {tol_name} = {interp_eps} * source_box_extent",
                        f"<> {hit_mode_name} = (1 if abs({q_name} - interp_nodes[mode_i[{iaxis}, ientry]]) < {tol_name} else 0)",
                        f"<> {hit_any_name} = sum(jq, (1 if abs({q_name} - interp_nodes[jq]) < {tol_name} else 0))",
                        f"<> {den_name} = sum(jq, (0 if abs({q_name} - interp_nodes[jq]) < {tol_name} else bary_w[jq] / ({q_name} - interp_nodes[jq])))",
                        f"<> {num_name} = (0 if {hit_mode_name} else bary_w[mode_i[{iaxis}, ientry]] / ({q_name} - interp_nodes[mode_i[{iaxis}, ientry]]))",
                        f"<> {basis_name} = ({hit_mode_name} if {hit_any_name} > 0 else {num_name} / {den_name})",
                    ]
                )
            len_terms.append(len_name)
            dist_terms.append(d_name)
            basis_terms.append(basis_name)

        # Guard against quadrature nodes that hit the singular point exactly.
        # For such nodes, the transformed Jacobian factor drives the contribution
        # to zero, but finite-precision evaluation of the kernel may produce
        # non-finite values (e.g. log(0)) and then 0*inf -> nan.
        dist2_expr = " + ".join(f"{d_name} * {d_name}" for d_name in dist_terms)
        setup_lines.append(f"active = active and ({dist2_expr} > 0)")

        quad_w_expr = "node_jac_base[inode]" + "".join(
            f" * {len_name}" for len_name in len_terms
        )
        basis_expr = " * ".join(basis_terms) if basis_terms else "1"
        setup_body = "\n".join(f"                {line}" for line in setup_lines)

        tunit = lp.make_kernel(
            "{[ientry,inode,jq]: 0<=ientry<n_entries and 0<=inode<n_nodes and 0<=jq<q_order}",
            [
                f"""
            for ientry, inode
{setup_body}
                <> quad_w = {quad_w_expr}
            end"""
            ]
            + quad_kernel_insns
            + [scaling_assignment]
            + [
                """
            result[ientry] = sum(inode, ((knl_val * knl_scaling * quad_w * """
                + basis_expr
                + """
                ) if active else 0)
            )
            """
            ],
            [
                lp.ValueArg("dim,n_entries,n_nodes,q_order", np.int32),
                lp.ValueArg("source_box_extent", geom_dtype),
                lp.GlobalArg("target_points", geom_dtype, "dim,n_entries"),
                lp.GlobalArg("decomposition_targets", geom_dtype, "dim,n_entries"),
                lp.GlobalArg("node_u", geom_dtype, "dim,n_nodes"),
                lp.GlobalArg("node_sign", geom_dtype, "dim,n_nodes"),
                lp.GlobalArg("node_jac_base", geom_dtype, "n_nodes"),
                lp.GlobalArg("interp_nodes", geom_dtype, "q_order"),
                lp.GlobalArg("bary_w", geom_dtype, "q_order"),
                lp.GlobalArg("mode_i", np.int32, "dim,n_entries"),
            ]
            + kernel_arg_types
            + [
                lp.GlobalArg(
                    "result", batched_value_dtype, "n_entries", is_output=True
                ),
                lp.TemporaryVariable("knl_scaling", batched_value_dtype),
            ],
            name="duffy_invariant_fused_table",
            lang_version=(2018, 2),
        )
        tunit = lp.fix_parameters(tunit, dim=self.dim)
        tunit = self._prepare_loopy_kernel_for_integral_kernel(tunit)
        tunit = lp.set_options(tunit, return_dict=True, no_numpy=True)
        tunit = lp.split_iname(tunit, "ientry", 64, outer_tag="g.0", inner_tag="l.0")
        tunit = lp.tag_inames(
            tunit,
            {
                "jq": "unr",
            },
        )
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
        n_nodes = node_data["n_nodes"]

        all_target_points = self._get_case_target_points()

        mode_axes = invariant_info["mode_axes"][local_entry_indices]
        mode_i = np.ascontiguousarray(mode_axes.T, dtype=np.int32)

        case_indices = invariant_info["case_indices"][local_entry_indices]
        target_point_indices = invariant_info["target_point_indices"][
            local_entry_indices
        ]

        target_points = np.ascontiguousarray(
            all_target_points[:, case_indices, target_point_indices], dtype=geom_dtype
        )
        decomposition_targets = np.ascontiguousarray(
            np.clip(target_points, 0.0, self.source_box_extent), dtype=geom_dtype
        )

        xi, bw = self._get_barycentric_data()
        prg = self._get_fused_invariant_duffy_table_program(queue, n_entries, n_nodes)

        queue_is_cl = isinstance(queue, cl.CommandQueue)
        if hasattr(prg, "executor"):
            if queue_is_cl:
                prg_exec = _get_fused_duffy_table_executor(queue.context, prg)
            else:
                prg_exec = prg.executor()
        else:
            prg_exec = prg

        if queue_is_cl:
            import pyopencl.array as cla

            target_points_arg = cla.to_device(
                queue, np.ascontiguousarray(target_points, dtype=geom_dtype)
            )
            decomposition_targets_arg = cla.to_device(
                queue, np.ascontiguousarray(decomposition_targets, dtype=geom_dtype)
            )
            node_u_arg = cla.to_device(
                queue, np.ascontiguousarray(node_data["node_u"], dtype=geom_dtype)
            )
            node_sign_arg = cla.to_device(
                queue, np.ascontiguousarray(node_data["node_sign"], dtype=geom_dtype)
            )
            node_jac_base_arg = cla.to_device(
                queue,
                np.ascontiguousarray(node_data["node_jac_base"], dtype=geom_dtype),
            )
            xi_arg = cla.to_device(queue, np.ascontiguousarray(xi, dtype=geom_dtype))
            bw_arg = cla.to_device(queue, np.ascontiguousarray(bw, dtype=geom_dtype))
            mode_i_arg = cla.to_device(queue, mode_i)
        else:
            target_points_arg = np.ascontiguousarray(target_points, dtype=geom_dtype)
            decomposition_targets_arg = np.ascontiguousarray(
                decomposition_targets, dtype=geom_dtype
            )
            node_u_arg = np.ascontiguousarray(node_data["node_u"], dtype=geom_dtype)
            node_sign_arg = np.ascontiguousarray(
                node_data["node_sign"], dtype=geom_dtype
            )
            node_jac_base_arg = np.ascontiguousarray(
                node_data["node_jac_base"], dtype=geom_dtype
            )
            xi_arg = np.ascontiguousarray(xi, dtype=geom_dtype)
            bw_arg = np.ascontiguousarray(bw, dtype=geom_dtype)
            mode_i_arg = mode_i

        common_kwargs = dict(
            source_box_extent=geom_dtype(self.source_box_extent),
            target_points=target_points_arg,
            decomposition_targets=decomposition_targets_arg,
            node_u=node_u_arg,
            node_sign=node_sign_arg,
            node_jac_base=node_jac_base_arg,
            interp_nodes=xi_arg,
            bary_w=bw_arg,
            mode_i=mode_i_arg,
        )
        if kernel_kwargs:
            common_kwargs.update(kernel_kwargs)

        if queue_is_cl:
            _, res = prg_exec(queue, **common_kwargs)
        else:
            _, res = prg_exec(**common_kwargs)

        result = res["result"]
        if hasattr(result, "get"):
            result = result.get()

        return self._entry_values_in_table_dtype(
            result, "Batched DuffyRadial kernel"
        )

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

        # Keep table data symmetry-reduced to minimize cache/storage size.
        # Call progress step for the legacy "symmetry fill" stage even though
        # propagation is intentionally disabled.
        t_symmetry_fill_start = time.perf_counter()
        t_symmetry_fill_end = t_symmetry_fill_start
        self._progress_step()

        # Recorded here, on completion, and not only by the routing
        # dispatcher: this method is public and callers use it directly, so
        # a table it finished would otherwise report "unknown" and lose the
        # provenance from its serialized payload.  The dispatcher still
        # records it up front so a fallback can overwrite it with
        # "scalar-fallback" after a failed attempt.
        self._record_build_routing("batched")
        self.is_built = True

        t_total_end = time.perf_counter()
        self.last_duffy_build_timings = {
            "invariant_info_s": t_invariant_end - t_invariant_start,
            "quadrature_s": t_quadrature_end - t_quadrature_start,
            "scatter_s": t_scatter_end - t_scatter_start,
            "symmetry_fill_s": t_symmetry_fill_end - t_symmetry_fill_start,
            "total_s": t_total_end - t_total_start,
            "n_entries": int(n_entries),
        }

    def _build_normalizer_table_fast_gauss_legendre(self, pb=None):
        if self.dim != 2:
            return False

        ref_nodes, ref_weights = np.polynomial.legendre.leggauss(self.quad_order)
        expected_nodes = 0.5 * self.source_box_extent * (ref_nodes + 1.0)

        axis_nodes = np.array(
            [p[self.dim - 1] for p in self.q_points[: self.quad_order]],
            dtype=np.float64,
        )
        node_tol = 1024 * np.finfo(np.float64).eps * max(1.0, self.source_box_extent)
        if not np.allclose(axis_nodes, expected_nodes, atol=node_tol, rtol=0.0):
            return False

        axis_weights = (0.5 * self.source_box_extent * ref_weights).astype(self.dtype)
        self.mode_normalizers[:] = np.multiply.outer(
            axis_weights, axis_weights
        ).reshape(-1)

        if pb is not None:
            pb.progress(self.n_q_points)

        return True

    def build_normalizer_table(self, pool=None, pb=None):
        """Build mode integrals on ``[0, source_box_extent]**2`` for 2D log-scaled kernels."""
        assert self.dim == 2

        if self._build_normalizer_table_fast_gauss_legendre(pb=pb):
            return

        ref_nodes, ref_weights = np.polynomial.legendre.leggauss(self.quad_order)
        pts = 0.5 * self.source_box_extent * (ref_nodes + 1.0)
        wts = 0.5 * self.source_box_extent * ref_weights
        xi = np.asarray(
            [p[self.dim - 1] for p in self.q_points[: self.quad_order]],
            dtype=np.float64,
        )
        bary_w = barycentric_lagrange_weights(xi)
        w1d = np.array(
            [
                np.dot(wts, evaluate_lagrange_basis_1d(xi, k, pts, weights=bary_w))
                for k in range(self.quad_order)
            ],
            dtype=self.dtype,
        )
        self.mode_normalizers[:] = np.multiply.outer(w1d, w1d).reshape(-1)
        if pb is not None:
            pb.progress(self.n_q_points)

    def _progress_step(self, nsteps=1):
        if self.pb is not None and nsteps > 0:
            self.pb.progress(nsteps)

    def _make_duffy_build_config(
        self,
        radial_rule,
        regular_quad_order,
        radial_quad_order,
        mp_dps,
        auto_tune_orders,
        auto_tune_samples,
        auto_tune_floor_factor,
        auto_tune_candidates,
        kwargs,
    ):
        legacy_kwargs = dict(kwargs)
        if "deg_theta" in legacy_kwargs:
            legacy_deg_theta = legacy_kwargs.pop("deg_theta")
            if legacy_deg_theta is not None:
                regular_quad_order = legacy_deg_theta

        return DuffyBuildConfig(
            radial_rule=radial_rule,
            regular_quad_order=regular_quad_order,
            radial_quad_order=radial_quad_order,
            mp_dps=mp_dps,
            auto_tune_orders=auto_tune_orders,
            auto_tune_samples=auto_tune_samples,
            auto_tune_floor_factor=auto_tune_floor_factor,
            auto_tune_candidates=auto_tune_candidates,
        )

    def _resolve_duffy_build_config(self, build_config, queue, kernel_kwargs=None):
        if build_config.auto_tune_orders or build_config.auto_tune_candidates is not None:
            raise ValueError(
                "DuffyBuildConfig auto-tuning (auto_tune_orders / auto_tune_candidates) "
                "has been removed; pass explicit regular_quad_order and radial_quad_order "
                "(or 'auto' for dimension-based defaults)."
            )
        regular_quad_order = build_config.regular_quad_order
        radial_quad_order = build_config.radial_quad_order

        auto_requested = (
            _is_auto_quad_order(regular_quad_order)
            or _is_auto_quad_order(radial_quad_order)
        )
        if auto_requested:
            default_reg = 2 if self.dim == 1 else (16 if self.dim == 3 else 20)
            default_rad = 41 if self.dim == 1 else 61
            regular_quad_order = (
                default_reg
                if _is_auto_quad_order(regular_quad_order)
                else int(regular_quad_order)
            )
            radial_quad_order = (
                default_rad
                if _is_auto_quad_order(radial_quad_order)
                else int(radial_quad_order)
            )
        else:
            regular_quad_order = int(regular_quad_order)
            radial_quad_order = int(radial_quad_order)
        self.last_duffy_order_selection = {
            "auto_tuned": False,
            "selected_regular_quad_order": regular_quad_order,
            "selected_radial_quad_order": radial_quad_order,
        }

        return DuffyBuildConfig(
            radial_rule=build_config.radial_rule,
            regular_quad_order=regular_quad_order,
            radial_quad_order=radial_quad_order,
            mp_dps=build_config.mp_dps,
            auto_tune_orders=build_config.auto_tune_orders,
            auto_tune_samples=build_config.auto_tune_samples,
            auto_tune_floor_factor=build_config.auto_tune_floor_factor,
            auto_tune_candidates=build_config.auto_tune_candidates,
        )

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
        auto_tune_orders=False,
        auto_tune_samples=5,
        auto_tune_floor_factor=8.0,
        auto_tune_candidates=None,
        **kwargs,
    ):
        _require_integrable_duffy_kernel(self.integral_knl)
        if build_config is None:
            build_config = self._make_duffy_build_config(
                radial_rule=radial_rule,
                regular_quad_order=regular_quad_order,
                radial_quad_order=radial_quad_order,
                mp_dps=mp_dps,
                auto_tune_orders=auto_tune_orders,
                auto_tune_samples=auto_tune_samples,
                auto_tune_floor_factor=auto_tune_floor_factor,
                auto_tune_candidates=auto_tune_candidates,
                kwargs=kwargs,
            )
        else:
            if not isinstance(build_config, DuffyBuildConfig):
                raise TypeError("build_config must be a DuffyBuildConfig")
            if kwargs:
                build_config = self._make_duffy_build_config(
                    radial_rule=build_config.radial_rule,
                    regular_quad_order=build_config.regular_quad_order,
                    radial_quad_order=build_config.radial_quad_order,
                    mp_dps=build_config.mp_dps,
                    auto_tune_orders=build_config.auto_tune_orders,
                    auto_tune_samples=build_config.auto_tune_samples,
                    auto_tune_floor_factor=build_config.auto_tune_floor_factor,
                    auto_tune_candidates=build_config.auto_tune_candidates,
                    kwargs=kwargs,
                )

        if (
            queue is not None
            and cl_ctx is not None
            and hasattr(queue, "context")
            and queue.context != cl_ctx
        ):
            raise ValueError("queue context does not match cl_ctx")

        if (
            queue is None
            and cl_ctx is not None
            and self._supports_batched_duffy_builder()
        ):
            queue = cl.CommandQueue(cl_ctx)

        kernel_kwargs = self._extract_integral_kernel_runtime_kwargs(kwargs)
        build_config = self._resolve_duffy_build_config(
            build_config,
            queue=queue,
            kernel_kwargs=kernel_kwargs,
        )

        kernel_name = (
            self.integral_knl.__class__.__name__
            if self.integral_knl is not None
            else "<no-sumpy-kernel>"
        )
        source_level = getattr(self, "source_box_level", "n/a")
        logger.info(
            "[duffy:start] dim=%d q=%d kernel=%s level=%s extent=%.6g "
            "dtype=%s rule=%s regular_q=%s radial_q=%s",
            self.dim,
            self.quad_order,
            kernel_name,
            source_level,
            float(self.source_box_extent),
            np.dtype(self.dtype).name,
            build_config.radial_rule,
            build_config.regular_quad_order,
            build_config.radial_quad_order,
        )

        def _log_duffy_finish(builder_mode):
            timings = self.last_duffy_build_timings or {}
            logger.info(
                "[duffy:done] mode=%s dim=%d kernel=%s entries=%s total=%.3fs "
                "quad=%.3fs invariant=%.3fs scatter=%.3fs normalizer=%.3fs",
                builder_mode,
                self.dim,
                kernel_name,
                timings.get("n_entries", "n/a"),
                float(
                    timings.get("total_with_normalizer_s", timings.get("total_s", 0.0))
                ),
                float(timings.get("quadrature_s", 0.0)),
                float(timings.get("invariant_info_s", 0.0)),
                float(timings.get("scatter_s", 0.0)),
                float(timings.get("normalizer_s", 0.0)),
            )

        if self.pb is not None:
            self.pb.draw()

        normalizer_s = 0.0
        if self.dim == 2:
            t_normalizer_start = time.perf_counter()
            self.build_normalizer_table(pb=self.pb)
            normalizer_s = time.perf_counter() - t_normalizer_start
            self.has_normalizers = True
        else:
            self.has_normalizers = False

        if build_config.radial_rule == "adaptive":
            if not self._scalar_duffy_fallback_is_safe():
                raise RuntimeError(
                    "Adaptive DuffyRadial scalar build is not supported for "
                    f"wrapped kernel {self.integral_knl.__class__.__name__}; "
                    "use a fixed tanh-sinh radial rule so the batched path can "
                    "preserve wrapper postprocessing"
                )

            logger.info(
                "[duffy:builder] mode=scalar-adaptive dim=%d kernel=%s",
                self.dim,
                kernel_name,
            )
            return_value = self._build_table_via_duffy_radial_scalar(
                radial_rule=build_config.radial_rule,
                deg_theta=int(build_config.regular_quad_order),
                radial_quad_order=int(build_config.radial_quad_order),
                mp_dps=build_config.mp_dps,
                kernel_kwargs=kernel_kwargs,
            )
            self._record_build_routing("scalar-adaptive")
            if self.last_duffy_build_timings is not None:
                self.last_duffy_build_timings["normalizer_s"] = normalizer_s
                self.last_duffy_build_timings["total_with_normalizer_s"] = (
                    self.last_duffy_build_timings["total_s"] + normalizer_s
                )
            _log_duffy_finish("scalar-adaptive")
            if self.pb is not None:
                self.pb.finished()
            return return_value

        if self.integral_knl is None:
            raise ValueError(
                "DuffyRadial loopy builder requires sumpy_kernel (integral_knl)"
            )

        if build_config.radial_rule not in {"tanh-sinh-fast", "tanh-sinh"}:
            raise ValueError(
                "DuffyRadial loopy builder supports only tanh-sinh and "
                "tanh-sinh-fast radial rules"
            )

        # Prefer the batched builder whenever an OpenCL queue or context is
        # available; without either, fall through to the scalar builder
        # rather than raising (the manager and table APIs still default the
        # queue to None).
        use_batched_builder = self._supports_batched_duffy_builder() and (
            queue is not None or cl_ctx is not None
        )

        if use_batched_builder:
            if queue is None:
                if cl_ctx is not None:
                    queue = cl.CommandQueue(cl_ctx)
                else:
                    raise ValueError(
                        "queue (or cl_ctx) is required for batched DuffyRadial "
                        "table builds"
                    )
            elif (
                cl_ctx is not None
                and hasattr(queue, "context")
                and queue.context != cl_ctx
            ):
                raise ValueError("queue context does not match cl_ctx")

            device_name = getattr(getattr(queue, "device", None), "name", "unknown")
            logger.info(
                "[duffy:builder] mode=batched dim=%d kernel=%s device=%s",
                self.dim,
                kernel_name,
                device_name,
            )
            # Not recorded here: the public batched builder records
            # "batched" on its own completion.  A pre-call record would
            # survive a failure that refuses the fallback, leaving a
            # rebuilt-but-unchanged table claiming a batched provenance
            # for data an earlier build produced.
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
                        "Batched DuffyRadial build failed for wrapped kernel "
                        f"{self.integral_knl.__class__.__name__}; scalar fallback "
                        "is disabled because it may drop wrapper postprocessing"
                    ) from exc

                if _duffy_fallback_is_disabled():
                    raise RuntimeError(
                        "Batched DuffyRadial build failed for "
                        f"{self.integral_knl.__class__.__name__} (dim={self.dim}) "
                        f"and the scalar fallback is refused because "
                        f"{DUFFY_NO_FALLBACK_ENV_VAR} is set: {reason}"
                    ) from exc

                # A fallback silently changes the cost class (per-entry
                # interpreted quadrature instead of one batched kernel) and
                # the converged accuracy at fixed orders, so it is reported
                # three ways: the log, a RuntimeWarning that survives a run
                # without logging configured, and recorded state on the table
                # that is persisted with the cached payload.
                logger.warning(
                    "Batched DuffyRadial build failed for %s (%s); falling back "
                    "to scalar builder",
                    self.integral_knl.__class__.__name__,
                    type(exc).__name__,
                    exc_info=exc,
                )
                warnings.warn(
                    "Batched DuffyRadial table build failed for "
                    f"{self.integral_knl.__class__.__name__} (dim={self.dim}); "
                    f"falling back to the scalar per-entry builder: {reason}. "
                    f"Set {DUFFY_NO_FALLBACK_ENV_VAR}=1 to make this an error.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                logger.info(
                    "[duffy:builder] mode=scalar-fallback dim=%d kernel=%s",
                    self.dim,
                    kernel_name,
                )
                return_value = self._build_table_via_duffy_radial_scalar(
                    build_config.radial_rule,
                    int(build_config.regular_quad_order),
                    int(build_config.radial_quad_order),
                    build_config.mp_dps,
                    kernel_kwargs=kernel_kwargs,
                )
                # after the builder returned, so a fallback that itself
                # failed does not leave its routing on the table
                self._record_build_routing("scalar-fallback", reason=reason)
        else:
            if not self._scalar_duffy_fallback_is_safe():
                raise RuntimeError(
                    "Scalar DuffyRadial build is not supported for wrapped "
                    f"kernel {self.integral_knl.__class__.__name__}; use a "
                    "batched-capable configuration to preserve wrapper "
                    "postprocessing"
                )

            logger.info(
                "[duffy:builder] mode=scalar dim=%d kernel=%s",
                self.dim,
                kernel_name,
            )
            return_value = self._build_table_via_duffy_radial_scalar(
                build_config.radial_rule,
                int(build_config.regular_quad_order),
                int(build_config.radial_quad_order),
                build_config.mp_dps,
                kernel_kwargs=kernel_kwargs,
            )
            self._record_build_routing("scalar")
        if self.last_duffy_build_timings is not None:
            self.last_duffy_build_timings["normalizer_s"] = normalizer_s
            self.last_duffy_build_timings["total_with_normalizer_s"] = (
                self.last_duffy_build_timings["total_s"] + normalizer_s
            )
        # Report the routing that actually ran, not the routing that was
        # attempted: a scalar fallback must not be logged as "batched".
        _log_duffy_finish(
            self.build_routing
            or ("batched" if use_batched_builder else "scalar")
        )
        if self.pb is not None:
            self.pb.finished()
        return return_value

    # }}} End build table via DuffyRadial

    # {{{ build table (driver)

    def build_table(self, cl_ctx=None, queue=None, build_config=None, **kwargs):
        """Fill in this table, by way of the Duffy radial builder.

        The entry point the table manager calls.  Which Duffy path actually
        runs -- and, when the batched one gives way to the scalar one, why --
        is decided a level down in :meth:`build_table_via_duffy_radial` and
        recorded on the table as ``build_routing`` and
        ``build_fallback_reason``.
        """
        if kwargs.get("inverse_droste"):
            raise ValueError("inverse_droste is unsupported by the Duffy builder")
        logger.info("[duffy] build_table invoked")
        self.build_table_via_duffy_radial(
            queue=queue,
            cl_ctx=cl_ctx,
            build_config=build_config,
            **kwargs,
        )

    # }}} End build table (driver)

    # {{{ build kernel exterior normalizer table

    def build_kernel_exterior_normalizer_table(
        self, cl_ctx=None, queue=None, *, config=None, **kwargs
    ):
        """Populate the exterior correction at this table's quadrature nodes.

        Pass a :class:`volumential.fractional.FractionalLaplacianExterior`.
        An existing fractional kernel carrying its order in ``s`` is also
        accepted. The calculation runs on the host in dimensions 1, 2 and 3.
        """
        from volumential.fractional import FractionalLaplacianExterior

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
