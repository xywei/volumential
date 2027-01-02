# SPDX-License-Identifier: MIT
"""Function extension with regularity constraints (L^2, C^0, C^1) and Goursat."""

import logging
from collections.abc import Callable
from typing import Any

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

def setup_cl_ctx(ctx=None, queue=None):
    """Return an OpenCL context, taken from *ctx*, *queue*, or created."""
    return ctx or (create_fp64_context() if queue is None else queue.context)

def setup_command_queue(ctx=None, queue=None):
    """Return a command queue, reusing *queue* when one is given."""
    return cl.CommandQueue(setup_cl_ctx(ctx, queue)) if queue is None else queue

def setup_array_context(actx=None, ctx=None, queue=None):
    """Return an array context, reusing *actx* when one is given."""
    return actx or PyOpenCLArrayContext(setup_command_queue(ctx=ctx, queue=queue))

def _places(tg, qbx, tol):
    qta = qbx.copy(target_association_tolerance=tol)
    return GeometryCollection(
        {"qbx": qbx, "qbx_target_assoc": qta, "targets": tg}, auto_where="qbx"
    ), qta

def _gmres(op, rhs, tol):
    return gmres(
        op, rhs, tol=tol, progress=True, stall_iterations=0, hard_failure=True
    )

def get_normal_vectors(queue, density_discr, loc_sign=-1) -> Any:
    """Return boundary normals pointing away from the extension domain."""
    n: Any = bind(density_discr, sym.normal(2).as_vector())(queue)
    return -n if loc_sign == 1 else (n if loc_sign == -1 else None)

def get_tangent_vectors(queue, density_discr, loc_sign) -> Any:
    """Return the boundary tangents, oriented with the domain on the left."""
    n = get_normal_vectors(queue, density_discr, loc_sign)
    return obj_array_1d([-1 * n[1], n[0]])

def get_path_length(queue, density_discr) -> Any:
    """Return the arclength of the boundary curve."""
    return bind(density_discr, sym.integral(2, 1, 1))(queue)

def get_arclength_parametrization_derivative(
    queue, density_discr, where=None
) -> tuple[Any, Any]:
    """Return ``(x'(s), y'(s))`` following the curve parametrization direction."""
    q: Any = setup_command_queue(queue=queue)
    xp, yp = sym.parametrization_derivative_matrix(2, 1, where)
    sp = (xp[0] ** 2 + yp[0] ** 2) ** 0.5
    return bind(density_discr, xp[0] / sp)(q), bind(density_discr, yp[0] / sp)(q)

def compute_constant_extension(
    queue, target_discr, qbx, density_discr, constant_val=0, actx=None
):
    """Constant extension."""
    actx = setup_array_context(actx=actx, queue=queue)
    pl, _ = _places(target_discr, qbx, 0.05)
    ex = sym.var("sigma") * 0 + constant_val
    return bind(pl, ex, auto_where=("qbx", "targets"))(actx, sigma=1).real, {}

def compute_harmonic_extension(
    queue, target_discr, qbx, density_discr, f, loc_sign=1,
    target_association_tolerance=0.05, gmres_tolerance=1e-14, actx=None,
    representation_mode="auto",
):
    """Harmonic extension with ``auto``, ``s_plus_d``, or ``d_only`` mode."""
    from sumpy.kernel import LaplaceKernel

    if representation_mode not in ("auto", "s_plus_d", "d_only"):
        raise ValueError("representation_mode must be 'auto', 's_plus_d', 'd_only'")
    if representation_mode == "d_only" and loc_sign != -1:
        raise ValueError("representation_mode='d_only' requires loc_sign=-1")
    actx = setup_array_context(actx=actx, queue=queue)
    pl, qta = _places(target_discr, qbx, target_association_tolerance)
    knl = LaplaceKernel(qbx.ambient_dim)
    use_d = (loc_sign == -1) if representation_mode == "auto" else (
        representation_mode == "d_only"
    )
    def _lp(d, lim):
        dp = sym.D(knl, d, qbx_forced_limit=lim)
        return dp if use_d else sym.S(knl, d, qbx_forced_limit=lim) + dp
    ss = sym.var("sigma")
    op = bind(pl, loc_sign * 0.5 * ss + _lp(ss, "avg"), ("qbx", "qbx"))
    rhs = bind(pl, sym.var("bc"), auto_where=("qbx", "qbx"))(actx, bc=f)
    gr = _gmres(op.scipy_op(actx, "sigma", dtype=np.float64), rhs, gmres_tolerance)
    sig, rep = gr.solution, _lp(ss, None)
    def _ev(p, t):
        return bind(p, rep, auto_where=("qbx_target_assoc", t))(actx, sigma=sig).real
    return _ev(pl, "targets"), {
        "gmres_result": gr, "qbx": qta, "places": pl, "representation": rep,
        "representation_mode": "d_only" if use_d else "s_plus_d", "density": sig,
        "eval_ext_f": lambda td: _ev(pl.merge({"targets_eval": td}), "targets_eval"),
    }

class GoursatKernel(ExpressionKernel):
    """Base class for 2D complex Goursat kernels used in biharmonic extension."""

    init_arg_names = ("dim",)
    has_efficient_scale_adjustment, mapper_method = False, "map_expression_kernel"
    _spec: tuple[str, Callable[..., tuple[Any, Any]] | None] = ("GoursatKnl", None)
    @property
    def is_complex_valued(self) -> bool:
        """Return ``True`` because Goursat kernels are complex-valued."""
        return True
    def __init__(self, dim=None):
        if dim != 2:
            raise NotImplementedError("unsupported dimensionality")
        d = sym.make_sym_vector("d", 2)
        z, cz = d[0] + var("I") * d[1], d[0] - var("I") * d[1]
        fn = self._spec[1]
        assert callable(fn)
        expr, sc = fn(z, cz, var("sqrt")(cz * z))
        super().__init__(2, expression=expr, global_scaling_const=sc)
    def __getinitargs__(self):
        return (self.dim,)
    def __repr__(self):
        return f"{self._spec[0]}{self.dim}D"

class ComplexLogKernel(GoursatKernel):
    """The Goursat kernel :math:`\\log |z| / (4 \\pi)`."""

    has_efficient_scale_adjustment = True
    _spec = ("CplxLogKnl", lambda z, c, r: (var("log")(r), 1 / (4 * var("pi"))))
    def adjust_for_kernel_scaling(self, expr, rscale, nderivatives):
        """Efficient rescaling."""
        if nderivatives == 0:
            import sumpy.symbolic as sp
            return expr + sp.log(rscale)
        return expr

class ComplexLinearLogKernel(GoursatKernel):
    """The Goursat kernel :math:`-\\bar{z} \\log |z| / (4 \\pi)`."""

    _spec = (
        "CplxLinLogKnl", lambda z, c, r: (c * var("log")(r), -1 / (4 * var("pi")))
    )

class ComplexLinearKernel(GoursatKernel):
    """The Goursat kernel :math:`-z / (8 \\pi)`."""

    has_efficient_scale_adjustment = True
    _spec = ("CplxLinKnl", lambda z, c, r: (z, -1 / (8 * var("pi"))))
    def adjust_for_kernel_scaling(self, expr, rscale, nderivatives):
        """Efficient rescaling of the kernel."""
        return rscale * expr

class ComplexFractionalKernel(GoursatKernel):
    """The Goursat kernel :math:`-i \\bar{z} / (4 \\pi z)`."""

    _spec = (
        "CplxFracKnl",
        lambda z, c, r: (np.complex128(-1j / (4 * np.pi)) * (c / z), 1),
    )

def get_extension_bie_symbolic_operator(loc_sign=1):
    """Return the symbolic Stokes BIE operator used by biharmonic extension."""
    logger.info("building extension BIE operator with loc_sign=%s", loc_sign)
    s, n = sym.make_sym_vector("sigma", 2), sym.make_sym_vector("normal", 2)
    m = sym.var("mu")
    return (
        loc_sign * 0.5 * s
        - StressletWrapper(dim=2).apply(s, n, m, qbx_forced_limit="avg")
        - StokesletWrapper(dim=2).apply(s, m, qbx_forced_limit="avg")
        + sym.Ones() * sym.integral(2, 1, s)
    )

def compute_biharmonic_extension(
    queue, target_discr, qbx, density_discr, f, fx, fy,
    target_association_tolerance=0.05, enforce_affine_match=False,
    actx=None, loc_sign=1,
):
    """Biharmonic extension for 2D domains."""
    from pytential.symbolic.pde.scalar import NeumannOperator
    from sumpy.kernel import LaplaceKernel

    actx = setup_array_context(actx=actx, queue=queue)
    if loc_sign not in (-1, 1):
        raise ValueError("loc_sign must be -1 or +1")
    def _ev(wh, ex: Any, **kw) -> Any:
        return bind(wh, ex)(actx, **kw)
    def _bc(v) -> Any:
        return BcastUntilActxArray(actx, v)
    nrm = get_normal_vectors(actx, density_discr, loc_sign=loc_sign)
    bie_ex: Any = get_extension_bie_symbolic_operator(loc_sign=loc_sign)
    op = bind(qbx, bie_ex)
    g_mu = _gmres(
        op.scipy_op(actx, "sigma", np.float64, mu=1.0, normal=nrm),
        _ev(qbx, sym.make_sym_vector("bc", 2), bc=[fy, -fx]), 1e-9,
    )
    mu = g_mu.solution
    ds_s = sym.make_sym_vector("arclength_parametrization_derivatives", 2)
    mu_s = sym.make_sym_vector("mu", 2)
    dx, dxc = ds_s[0] + 1j * ds_s[1], ds_s[0] - 1j * ds_s[1]
    rs, crs = mu_s[1] - 1j * mu_s[0], mu_s[1] + 1j * mu_s[0]
    clog, ks = ComplexLogKernel(2), (
        (ComplexLinearLogKernel(2), rs), (ComplexLinearKernel(2), crs),
        (ComplexFractionalKernel(2), rs * dx),
    )
    gs1, gs2, gd1 = (sym.IntG(k, (k,), (d,), qbx_forced_limit=None) for k, d in ks)
    gs1b, gs2b, gd1b = (
        sym.IntG(k, (k,), (d,), qbx_forced_limit=loc_sign) for k, d in ks
    )
    xp, yp = get_arclength_parametrization_derivative(actx, density_discr)
    dkw = {
        "mu": mu, "arclength_parametrization_derivatives": obj_array_1d([-xp, -yp]),
    }
    tan = get_tangent_vectors(actx, density_discr, loc_sign=loc_sign)
    v2_t = sum(tan[ax] * _ev(qbx, sym.IntG(
        AxisTargetDerivative(ax, ComplexLogKernel(2)), (clog,),
        (crs * dx + rs * dxc,), qbx_forced_limit=loc_sign,
    ), **dkw).real for ax in range(2))
    op_v1 = NeumannOperator(
        LaplaceKernel(2), loc_sign=loc_sign, use_l2_weighting=True
    )
    g_sig = _gmres(
        bind(qbx, op_v1.operator(var("sigma"))).scipy_op(actx, "sigma", np.float64),
        _ev(qbx, op_v1.get_sqrt_weight()) * (-1 * v2_t), 1e-9,
    )
    sig = g_sig.solution
    tp = (
        qbx.copy(target_association_tolerance=target_association_tolerance),
        target_discr,
    )
    def _rep(wh, lim, mp=None):
        kw = {"map_potentials": mp} if mp else {}
        return _ev(
            wh, op_v1.representation(var("sigma"), qbx_forced_limit=lim, **kw),
            sigma=sig,
        )
    v1, v1b = _rep(tp, None), _rep(qbx, loc_sign)
    gv1 = _rep(tp, None, lambda p: sym.grad(2, p))
    tn, dn = actx.thaw(target_discr.nodes()), actx.thaw(density_discr.nodes())
    irho = (1 / (8 * np.pi)) * _ev(qbx, sym.integral(2, 1, rs), mu=mu)
    ibmu = _ev(qbx, sym.integral(2, 1, mu_s), mu=mu)
    def _om(wh, s1o, s2o, d1o, v1v, nds):
        s1, s2 = _ev(wh, s1o, mu=mu).real, -1 * _ev(wh, s2o, mu=mu).real
        s3, d1 = (_bc(irho) * (nds[0] - 1j * nds[1])).real, _ev(wh, d1o, **dkw).real
        w = _bc(ibmu[0]) * nds[1] - _bc(ibmu[1]) * nds[0]
        return -(s1 + s2 + s3), d1 + v1v, w, d1
    os, od, ow, od1 = _om(tp, gs1, gs2, gd1, v1, tn)
    osb, odb, owb, _ = _om(qbx, gs1b, gs2b, gd1b, v1b, dn)
    gos = -(
        _ev(tp, sym.grad(2, gs1), mu=mu).real
        - _ev(tp, sym.grad(2, gs2), mu=mu).real
        + obj_array_1d([irho.real, irho.imag])
    )
    god = _ev(tp, sym.grad(2, gd1), **dkw).real + gv1
    gow, isym = obj_array_1d([-ibmu[1], ibmu[0]]), sym.integral(2, 1, var("i"))
    mc = (_ev(qbx, isym, i=f) - _ev(qbx, isym, i=osb + odb + owb)) / get_path_length(
        actx, density_discr
    )
    ext_f, gf = os + od + ow + _bc(mc), gos + god + gow
    info = {
        "gmres_result_mu": g_mu, "gmres_result_sigma": g_sig, "omega_S": os,
        "omega_D": od, "omega_W": ow, "omega_v1": v1, "omega_D1": od1,
        "affine_coeffs": (0.0, 0.0, 0.0),
    }
    if enforce_affine_match:
        eb = osb + odb + owb + _bc(mc)
        def _fl(a):
            return flatten(a, actx, leaf_class=DOFArray)
        rf = _fl((f - eb).real)
        xh, yh = actx.to_numpy(_fl(dn[0])), actx.to_numpy(_fl(dn[1]))
        aa, ab, ac = np.linalg.lstsq(
            np.vstack([xh, yh, np.ones_like(xh)]).T, actx.to_numpy(rf), rcond=None
        )[0]
        ext_f, gf = ext_f + aa * tn[0] + ab * tn[1] + ac, gf + obj_array_1d([aa, ab])
        ra = _fl((f - (eb + aa * dn[0] + ab * dn[1] + ac)).real)
        info.update({
            "affine_coeffs": (aa, ab, ac), "boundary_residual_before": rf,
            "boundary_residual_after": ra,
        })
    return ext_f.real, gf[0].real, gf[1].real, info
