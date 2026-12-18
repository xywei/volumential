# SPDX-License-Identifier: MIT
"""Function extension with regularity constraints.

Extension operators that continue a function given on a 2D curved domain to
the surrounding box, together with the Goursat-type :mod:`sumpy` kernels used
by the biharmonic extension:

1. :math:`L^2`: constant extension
2. :math:`C^0`: harmonic extension
3. :math:`C^1`: biharmonic extension
"""

import logging

import numpy as np

import pyopencl as cl
from arraycontext import BcastUntilActxArray, flatten
from meshmode.dof_array import DOFArray
from pymbolic import var
from pytential import GeometryCollection, bind, sym
from pytential.array_context import PyOpenCLArrayContext
from pytential.linalg.gmres import gmres
from pytential.symbolic.stokes import StokesletWrapper, StressletWrapper
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.kernel import AxisTargetDerivative, ExpressionKernel

from volumential._runtime.device import create_fp64_context


logger = logging.getLogger(__name__)


# {{{ helper functions


def setup_cl_ctx(ctx=None, queue=None):
    """Return an OpenCL context, taken from *ctx*, *queue*, or created."""
    if ctx is not None:
        return ctx
    return create_fp64_context() if queue is None else queue.context


def setup_command_queue(ctx=None, queue=None):
    """Return a command queue, reusing *queue* when one is given."""
    return cl.CommandQueue(setup_cl_ctx(ctx, queue)) if queue is None else queue


def setup_array_context(actx=None, ctx=None, queue=None):
    """Return an array context, reusing *actx* when one is given."""
    return actx if actx is not None else PyOpenCLArrayContext(setup_command_queue(ctx=ctx, queue=queue))


def _build_extension_places(target_geometry, qbx, target_association_tolerance):
    """Return the geometry collection holding QBX source, relaxed-assoc copy, and targets."""
    qbx_target_assoc = qbx.copy(target_association_tolerance=target_association_tolerance)
    places = GeometryCollection(
        {"qbx": qbx, "qbx_target_assoc": qbx_target_assoc, "targets": target_geometry},
        auto_where="qbx",
    )
    return places, qbx_target_assoc


def get_normal_vectors(queue, density_discr, loc_sign=-1):
    """Return boundary normals pointing away from the extension domain."""
    n = bind(density_discr, sym.normal(2).as_vector())(queue)
    if loc_sign == 1:
        return -n
    if loc_sign == -1:
        return n
    return None


def get_tangent_vectors(queue, density_discr, loc_sign):
    """Return the boundary tangents, oriented with the domain on the left."""
    normal = get_normal_vectors(queue, density_discr, loc_sign)
    return obj_array_1d([-1 * normal[1], normal[0]])


def get_path_length(queue, density_discr):
    """Return the arclength of the boundary curve."""
    return bind(density_discr, sym.integral(2, 1, 1))(queue)


def get_arclength_parametrization_derivative(queue, density_discr, where=None):
    """Return ``(x'(s), y'(s))`` following the curve parametrization direction."""
    queue = setup_command_queue(queue=queue)
    xp, yp = sym.parametrization_derivative_matrix(2, 1, where)
    sp = (xp[0] ** 2 + yp[0] ** 2) ** 0.5
    return bind(density_discr, xp[0] / sp)(queue), bind(density_discr, yp[0] / sp)(queue)


# }}} End helper functions

# {{{ constant and harmonic extensions


def compute_constant_extension(
    queue,
    target_discr,
    qbx,
    density_discr,
    constant_val=0,
    actx=None,
):
    """Constant extension."""
    actx = setup_array_context(actx=actx, queue=queue)
    places, _ = _build_extension_places(target_discr, qbx, 0.05)
    ext_f = bind(places, sym.var("sigma") * 0 + constant_val, auto_where=("qbx", "targets"))(
        actx, sigma=1
    ).real
    return ext_f, {}


def compute_harmonic_extension(
    queue,
    target_discr,
    qbx,
    density_discr,
    f,
    loc_sign=1,
    target_association_tolerance=0.05,
    gmres_tolerance=1e-14,
    actx=None,
    representation_mode="auto",
):
    """Harmonic extension.

    :param loc_sign: Extension domain side (negation of the original problem's ``loc_sign``).
    :param representation_mode: ``"auto"``, ``"s_plus_d"``, or ``"d_only"``.
    """
    from sumpy.kernel import LaplaceKernel

    actx = setup_array_context(actx=actx, queue=queue)
    places, qbx_stick_out = _build_extension_places(target_discr, qbx, target_association_tolerance)
    kernel = LaplaceKernel(qbx.ambient_dim)

    if representation_mode == "auto":
        use_d_only = loc_sign == -1
    elif representation_mode == "d_only":
        if loc_sign != -1:
            raise ValueError(
                "representation_mode='d_only' is only supported for interior "
                "extension (loc_sign=-1); use 's_plus_d' or 'auto' for exterior extension"
            )
        use_d_only = True
    elif representation_mode == "s_plus_d":
        use_d_only = False
    else:
        raise ValueError("representation_mode must be one of 'auto', 's_plus_d', 'd_only'")

    def _layer_pot(density, qbx_forced_limit):
        d_pot = sym.D(kernel, density, qbx_forced_limit=qbx_forced_limit)
        return d_pot if use_d_only else sym.S(kernel, density, qbx_forced_limit=qbx_forced_limit) + d_pot

    sigma_sym = sym.var("sigma")
    bdry_op_sym = loc_sign * 0.5 * sigma_sym + _layer_pot(sigma_sym, "avg")
    bound_op = bind(places, bdry_op_sym, auto_where=("qbx", "qbx"))
    bvp_rhs = bind(places, sym.var("bc"), auto_where=("qbx", "qbx"))(actx, bc=f)
    gmres_result = gmres(
        bound_op.scipy_op(actx, "sigma", dtype=np.float64),
        bvp_rhs,
        tol=gmres_tolerance,
        progress=True,
        stall_iterations=0,
        hard_failure=True,
    )
    sigma = gmres_result.solution
    representation_sym = _layer_pot(sigma_sym, None)

    ext_f = bind(places, representation_sym, auto_where=("qbx_target_assoc", "targets"))(
        actx, sigma=sigma
    ).real

    def eval_ext_f(target_discr):
        eval_places = places.merge({"targets_eval": target_discr})
        return bind(eval_places, representation_sym, auto_where=("qbx_target_assoc", "targets_eval"))(
            actx, sigma=sigma
        ).real

    debugging_info = {
        "gmres_result": gmres_result,
        "qbx": qbx_stick_out,
        "places": places,
        "representation": representation_sym,
        "representation_mode": "d_only" if use_d_only else "s_plus_d",
        "density": sigma,
        "eval_ext_f": eval_ext_f,
    }
    return ext_f, debugging_info


# }}}

# {{{ Goursat kernels


class GoursatKernel(ExpressionKernel):
    """Base class for 2D complex Goursat kernels used in biharmonic extension."""

    init_arg_names = ("dim",)
    is_complex_valued = True
    has_efficient_scale_adjustment = False
    mapper_method = "map_expression_kernel"
    _repr_prefix = "GoursatKnl"

    def __init__(self, dim=None):
        if dim != 2:
            raise NotImplementedError("unsupported dimensionality")
        d = sym.make_sym_vector("d", 2)
        z = d[0] + var("I") * d[1]
        conj_z = d[0] - var("I") * d[1]
        r = var("sqrt")(np.dot(conj_z, z))
        expr, scaling = self._build_expr_and_scaling(z, conj_z, r)
        super().__init__(2, expression=expr, global_scaling_const=scaling)

    def __getinitargs__(self):
        return (self.dim,)

    def __repr__(self):
        return f"{self._repr_prefix}{self.dim}D"


class ComplexLogKernel(GoursatKernel):
    """The Goursat kernel :math:`\\log |z| / (4 \\pi)`."""

    has_efficient_scale_adjustment = True
    _repr_prefix = "CplxLogKnl"

    @staticmethod
    def _build_expr_and_scaling(z, conj_z, r):
        return var("log")(r), 1 / (4 * var("pi"))

    def adjust_for_kernel_scaling(self, expr, rscale, nderivatives):
        """Efficient rescaling."""
        if self.dim != 2:
            raise NotImplementedError("unsupported dimensionality")
        if nderivatives == 0:
            import sumpy.symbolic as sp

            return expr + sp.log(rscale)
        return expr


class ComplexLinearLogKernel(GoursatKernel):
    """The Goursat kernel :math:`-\\bar{z} \\log |z| / (4 \\pi)`."""

    _repr_prefix = "CplxLinLogKnl"

    @staticmethod
    def _build_expr_and_scaling(z, conj_z, r):
        return conj_z * var("log")(r), -1 / (4 * var("pi"))


class ComplexLinearKernel(GoursatKernel):
    """The Goursat kernel :math:`-z / (8 \\pi)`."""

    has_efficient_scale_adjustment = True
    _repr_prefix = "CplxLinKnl"

    @staticmethod
    def _build_expr_and_scaling(z, conj_z, r):
        return z, -1 / (8 * var("pi"))

    def adjust_for_kernel_scaling(self, expr, rscale, nderivatives):
        """Efficient rescaling of the kernel."""
        if self.dim != 2:
            raise NotImplementedError("unsupported dimensionality")
        return rscale * expr


class ComplexFractionalKernel(GoursatKernel):
    """The Goursat kernel :math:`-i \\bar{z} / (4 \\pi z)`."""

    _repr_prefix = "CplxFracKnl"

    @staticmethod
    def _build_expr_and_scaling(z, conj_z, r):
        return np.complex128(-1j / (4 * np.pi)) * (conj_z / z), 1


# }}}

# {{{ biharmonic extension


def get_extension_bie_symbolic_operator(loc_sign=1):
    """Return the symbolic Stokes BIE operator used by the biharmonic extension."""
    logger.info("building extension BIE operator with loc_sign=%s", loc_sign)
    sigma_sym = sym.make_sym_vector("sigma", 2)
    nvec_sym = sym.make_sym_vector("normal", 2)
    mu_sym = sym.var("mu")
    return (
        loc_sign * 0.5 * sigma_sym
        - StressletWrapper(dim=2).apply(sigma_sym, nvec_sym, mu_sym, qbx_forced_limit="avg")
        - StokesletWrapper(dim=2).apply(sigma_sym, mu_sym, qbx_forced_limit="avg")
        + sym.Ones() * sym.integral(2, 1, sigma_sym)
    )


def compute_biharmonic_extension(
    queue,
    target_discr,
    qbx,
    density_discr,
    f,
    fx,
    fy,
    target_association_tolerance=0.05,
    enforce_affine_match=False,
    actx=None,
    loc_sign=1,
):
    """Biharmonic extension for 2D domains.

    :param loc_sign: ``+1`` evaluates the exterior side and ``-1`` the interior side.
    :param enforce_affine_match: If *True*, perform a boundary least-squares affine correction.
    """
    from pytential.symbolic.pde.scalar import NeumannOperator
    from sumpy.kernel import LaplaceKernel

    dim = 2
    actx = setup_array_context(actx=actx, queue=queue)
    if loc_sign not in (-1, 1):
        raise ValueError("loc_sign must be -1 or +1")
    qbx_forced_limit = loc_sign

    normal = get_normal_vectors(actx, density_discr, loc_sign=loc_sign)
    bound_op = bind(qbx, get_extension_bie_symbolic_operator(loc_sign=loc_sign))
    bvp_rhs = bind(qbx, sym.make_sym_vector("bc", dim))(actx, bc=[fy, -fx])
    gmres_result_mu = gmres(
        bound_op.scipy_op(actx, "sigma", np.float64, mu=1.0, normal=normal),
        bvp_rhs, tol=1e-9, progress=True, stall_iterations=0, hard_failure=True,
    )
    mu = gmres_result_mu.solution

    arclen_sym = sym.make_sym_vector("arclength_parametrization_derivatives", dim)
    mu_sym = sym.make_sym_vector("mu", dim)
    dxids_sym = arclen_sym[0] + 1j * arclen_sym[1]
    dxids_conj_sym = arclen_sym[0] - 1j * arclen_sym[1]
    rho_sym = mu_sym[1] - 1j * mu_sym[0]
    conj_rho_sym = mu_sym[1] + 1j * mu_sym[0]

    cplx_log, cplx_lin_log = ComplexLogKernel(dim), ComplexLinearLogKernel(dim)
    cplx_lin, cplx_frac = ComplexLinearKernel(dim), ComplexFractionalKernel(dim)

    def _goursat_ops(limit):
        return (
            sym.IntG(cplx_lin_log, (cplx_lin_log,), (rho_sym,), qbx_forced_limit=limit),
            sym.IntG(cplx_lin, (cplx_lin,), (conj_rho_sym,), qbx_forced_limit=limit),
            sym.IntG(cplx_frac, (cplx_frac,), (rho_sym * dxids_sym,), qbx_forced_limit=limit),
        )

    GS1, GS2, GD1 = _goursat_ops(None)  # noqa: N806
    GS1_bdry, GS2_bdry, GD1_bdry = _goursat_ops(qbx_forced_limit)  # noqa: N806
    GD2 = [  # noqa: N806
        sym.IntG(
            AxisTargetDerivative(ax, ComplexLogKernel(dim)),
            (cplx_log,),
            (conj_rho_sym * dxids_sym + rho_sym * dxids_conj_sym,),
            qbx_forced_limit=qbx_forced_limit,
        )
        for ax in range(dim)
    ]

    xp, yp = get_arclength_parametrization_derivative(actx, density_discr)
    arclen_vec = obj_array_1d([-xp, -yp])
    tangent = get_tangent_vectors(actx, density_discr, loc_sign=qbx_forced_limit)

    grad_v2 = [
        bind(qbx, GD2[ax])(actx, mu=mu, arclength_parametrization_derivatives=arclen_vec).real
        for ax in range(dim)
    ]
    v2_tangent_der = sum(tangent[ax] * grad_v2[ax] for ax in range(dim))

    operator_v1 = NeumannOperator(LaplaceKernel(dim), loc_sign=qbx_forced_limit, use_l2_weighting=True)
    bound_op_v1 = bind(qbx, operator_v1.operator(var("sigma")))
    sqrt_weight = bind(qbx, operator_v1.get_sqrt_weight())(actx)
    gmres_result_sigma = gmres(
        bound_op_v1.scipy_op(actx, "sigma", dtype=np.float64),
        sqrt_weight * (-1 * v2_tangent_der),
        tol=1e-9, progress=True, stall_iterations=0, hard_failure=True,
    )
    sigma = gmres_result_sigma.solution
    qbx_stick_out = qbx.copy(target_association_tolerance=target_association_tolerance)
    target_pair = (qbx_stick_out, target_discr)

    v1 = bind(target_pair, operator_v1.representation(var("sigma"), qbx_forced_limit=None))(actx, sigma=sigma)
    grad_v1 = bind(
        target_pair,
        operator_v1.representation(var("sigma"), qbx_forced_limit=None, map_potentials=lambda p: sym.grad(dim, p)),
    )(actx, sigma=sigma)
    v1_bdry = bind(qbx, operator_v1.representation(var("sigma"), qbx_forced_limit=qbx_forced_limit))(
        actx, sigma=sigma
    )

    target_nodes = actx.thaw(target_discr.nodes())
    density_nodes = actx.thaw(density_discr.nodes())
    bcast = lambda v: BcastUntilActxArray(actx, v)  # noqa: E731

    int_rho = (1 / (8 * np.pi)) * bind(qbx, sym.integral(dim, 1, rho_sym))(actx, mu=mu)
    int_bdry_mu = bind(qbx, sym.integral(dim, 1, sym.make_sym_vector("mu", dim)))(actx, mu=mu)

    def _eval_omegas(where, gs1, gs2, gd1, v1_val, nodes):
        s1 = bind(where, gs1)(actx, mu=mu).real
        s2 = -1 * bind(where, gs2)(actx, mu=mu).real
        s3 = (bcast(int_rho) * (nodes[0] - 1j * nodes[1])).real
        d1 = bind(where, gd1)(actx, mu=mu, arclength_parametrization_derivatives=arclen_vec).real
        w = bcast(int_bdry_mu[0]) * nodes[1] - bcast(int_bdry_mu[1]) * nodes[0]
        return -(s1 + s2 + s3), d1 + v1_val, w, d1

    omega_S, omega_D, omega_W, omega_D1 = _eval_omegas(target_pair, GS1, GS2, GD1, v1, target_nodes)  # noqa: N806
    omega_S_bdry, omega_D_bdry, omega_W_bdry, _ = _eval_omegas(qbx, GS1_bdry, GS2_bdry, GD1_bdry, v1_bdry, density_nodes)  # noqa: N806

    grad_omega_S = -(  # noqa: N806
        bind(target_pair, sym.grad(dim, GS1))(actx, mu=mu).real
        - bind(target_pair, sym.grad(dim, GS2))(actx, mu=mu).real
        + obj_array_1d([int_rho.real, int_rho.imag])
    )
    grad_omega_D = (  # noqa: N806
        bind(target_pair, sym.grad(dim, GD1))(actx, mu=mu, arclength_parametrization_derivatives=arclen_vec).real
        + grad_v1
    )
    grad_omega_W = obj_array_1d([-int_bdry_mu[1], int_bdry_mu[0]])  # noqa: N806

    int_bdry = bind(qbx, sym.integral(dim, 1, var("integrand")))(
        actx, integrand=omega_S_bdry + omega_D_bdry + omega_W_bdry
    )
    int_interior_func_bdry = bind(qbx, sym.integral(2, 1, var("integrand")))(actx, integrand=f)
    matching_const = (int_interior_func_bdry - int_bdry) / get_path_length(actx, density_discr)

    ext_f = omega_S + omega_D + omega_W + bcast(matching_const)
    grad_f = grad_omega_S + grad_omega_D + grad_omega_W

    debugging_info = {
        "gmres_result_mu": gmres_result_mu,
        "gmres_result_sigma": gmres_result_sigma,
        "omega_S": omega_S,
        "omega_D": omega_D,
        "omega_W": omega_W,
        "omega_v1": v1,
        "omega_D1": omega_D1,
        "affine_coeffs": (0.0, 0.0, 0.0),
    }

    if enforce_affine_match:
        ext_bdry = omega_S_bdry + omega_D_bdry + omega_W_bdry + bcast(matching_const)
        residual_flat = flatten((f - ext_bdry).real, actx, leaf_class=DOFArray)
        x_host = actx.to_numpy(flatten(density_nodes[0], actx, leaf_class=DOFArray))
        y_host = actx.to_numpy(flatten(density_nodes[1], actx, leaf_class=DOFArray))
        design = np.vstack([x_host, y_host, np.ones_like(x_host)]).T
        affine_a, affine_b, affine_c = np.linalg.lstsq(
            design, actx.to_numpy(residual_flat), rcond=None
        )[0]
        ext_f = ext_f + affine_a * target_nodes[0] + affine_b * target_nodes[1] + affine_c
        grad_f = grad_f + obj_array_1d([affine_a, affine_b])
        ext_bdry_corr = ext_bdry + affine_a * density_nodes[0] + affine_b * density_nodes[1] + affine_c
        debugging_info.update({
            "affine_coeffs": (affine_a, affine_b, affine_c),
            "boundary_residual_before": residual_flat,
            "boundary_residual_after": flatten((f - ext_bdry_corr).real, actx, leaf_class=DOFArray),
        })

    return ext_f.real, grad_f[0].real, grad_f[1].real, debugging_info


# }}} End biharmonic extension
