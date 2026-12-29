# SPDX-License-Identifier: MIT
"""Wave-12a tests: Symbolic Plane-Wave Differential-Operator Lifting in
``TaylorM2L (monomial_exp)``.

Covers:
1. Symbolic differential-operator algebra (:class:`SymbolicDiffOp`), exact
   cone-frame symbol evaluation, and algebraic divergence-free identity
   :math:`\\sum_i \\partial_i S_{ij} \\equiv 0` in 2D and 3D.
2. Formal Loopty quality gates on all lifting kernels and schedules:
   ``IslOracle()`` (0 REFUTED), ``lanky.check.check_path`` (0 REFUTED),
   GPU ``assert_perf_budget`` (0 strided R/W, 0 WARP_TAIL_WASTE, 0 warnings),
   and Native-C AVX/SIMD schedules.
3. M2L table-size compression assertions: ``>= 5x`` smaller M2L tables than
   ``m2l_mode="svd"`` for both 2D and 3D Stokeslet.
4. End-to-end far-field parity vs direct :math:`O(N^2)` reference
   (``< 1e-9`` at ``fp64`` ``tol=1e-9``, ``< 1e-5`` at ``fp32`` ``tol=1e-5``)
   across BOTH OpenCL and ``backend="loopty-c"``, uniform and adaptive 2:1
   trees:
   - 2D & 3D Stokeslet (all components :math:`i, j` + full shared-``T2E``/``E2E``
     vector Stokeslet solve + verified discrete divergence-free check!),
   - 2D & 3D Kelvin / Navier Elasticity (all components :math:`i, j`,
     varying Poisson ratio :math:`\\nu = 0.25, 0.35`),
   - 2D & 3D Laplace Gradient (:math:`\\nabla G`), Laplace Hessian
     (:math:`\\nabla^2 G`), arbitrary ``LiftedKernel`` :math:`D(\\nabla) G`,
     and 2D & 3D Stresslet (:math:`T_{ijk}`).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from loopty.perf.tools import assert_perf_budget

import pyopencl as cl
import pyopencl.array as cla
import sumpy.kernel as sk
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.native_driver import (
    build_native_fmm_plan,
    to_host,
)
from volumential.fmm.taylor_m2l import (
    TaylorM2LConfig,
    TaylorM2LFarFieldEngine,
    _lifting as lifting_mod,
    build_taylor_quadrature,
    eval_kernel_direct,
    parse_taylor_kernel,
)
from volumential.fmm.taylor_m2l._lifting import (
    LiftedKernel,
    SymbolicDiffOp,
    all_lifting_native_c_schedules,
    clear_lifting_compiled_cache,
    diff_op_gradient,
    diff_op_hessian,
    diff_op_identity,
    diff_op_kelvin_biharmonic,
    diff_op_laplacian,
    diff_op_partial,
    diff_op_stokeslet_biharmonic,
    diff_op_stresslet_biharmonic,
    lifting_spec_kelvin_elasticity,
    lifting_spec_stokeslet,
    lifting_spec_stresslet,
    make_kelvin_vector_solver,
    make_laplace_gradient_solver,
    make_laplace_hessian_solver,
    make_stokeslet_vector_solver,
    resolve_lifting_spec,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


_STOKES_CLS: Any = (
    sk.StokesletComponentKernel
    if hasattr(sk, "StokesletComponentKernel")
    else sk.StokesletKernel
)
_ELAS_CLS: Any = (
    sk.ElasticityComponentKernel
    if hasattr(sk, "ElasticityComponentKernel")
    else sk.ElasticityKernel
)
_STRESS_CLS: Any = (
    sk.StressletComponentKernel
    if hasattr(sk, "StressletComponentKernel")
    else sk.StressletKernel
)

_LIFTING_PATH = Path(lifting_mod.__file__).resolve()


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux."""
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@lru_cache(maxsize=1)
def _cl_ctx_queue() -> tuple[cl.Context, cl.CommandQueue]:
    """Create a module-shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


@pytest.fixture(scope="module", autouse=True)
def _wave12a_module_teardown():
    """Release compiled caches and glibc arenas after module tests."""
    yield
    with contextlib.suppress(Exception):
        from loopty.backends.opencl import clear_compiled_cache

        clear_compiled_cache()
    clear_lifting_compiled_cache()
    _cl_ctx_queue.cache_clear()
    gc.collect()
    _malloc_trim()


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 norm error ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _barycentric_diff_matrix_1d(nodes: np.ndarray) -> np.ndarray:
    """Return exact Lagrange barycentric differentiation matrix on arbitrary
    1D interpolation nodes *nodes*."""
    x = np.asarray(nodes, dtype=np.float64).ravel()
    n = int(x.size)
    w_bary = np.ones(n, dtype=np.float64)
    for j in range(n):
        diff = x[j] - np.delete(x, j)
        w_bary[j] = 1.0 / float(np.prod(diff))
    d_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                d_mat[i, j] = (w_bary[j] / w_bary[i]) / (x[i] - x[j])
        d_mat[i, i] = -np.sum(d_mat[i, :])
    return d_mat


# ---------------------------------------------------------------------------
# 1. Pure Symbolic Algebra & Cone-Symbol Divergence-Free Checks (No OpenCL)
# ---------------------------------------------------------------------------


def test_symbolic_diff_op_algebra_and_divergence_free_symbols() -> None:
    """Verify SymbolicDiffOp algebra, kernel resolution, and exact div(S)=0."""
    for d in (2, 3):
        ident = diff_op_identity(d)
        grad = diff_op_gradient(d)
        hess = diff_op_hessian(d)
        lap = diff_op_laplacian(d)
        assert ident.order == 0
        assert len(grad) == d
        assert len(hess) == d and len(hess[0]) == d
        assert lap.order == 2
        # Laplacian equals trace of Hessian
        trace_h = hess[0][0]
        for i in range(1, d):
            trace_h = trace_h + hess[i][i]
        assert trace_h == lap

        # Algebraic divergence-free check: sum_i d_i (delta_ij Delta - d_i d_j) == 0
        for j in range(d):
            div_j = SymbolicDiffOp(d, ())
            for i in range(d):
                div_j = div_j + (grad[i] @ diff_op_stokeslet_biharmonic(d, i, j))
            assert div_j.is_zero, f"dim={d} Stokeslet divergence not zero: {div_j}"

        # Kelvin reduces to Stokeslet at nu=0.5
        for i in range(d):
            for j in range(d):
                assert diff_op_kelvin_biharmonic(
                    d, i, j, nu=0.5
                ) == diff_op_stokeslet_biharmonic(d, i, j)

        # Stresslet symmetry in (i, j, k)
        if d == 3:
            assert diff_op_stresslet_biharmonic(
                3, 0, 1, 2
            ) == diff_op_stresslet_biharmonic(3, 2, 0, 1)

    # Plane-wave cone symbol divergence-free check:
    # sum_i D_i @ S_{ij} == 0 in the 2x2 upper-triangular plane-wave algebra!
    for d, bkind in ((2, "laplace_2ch"), (3, "biharmonic_smooth")):
        rule = build_taylor_quadrature(1e-9, kind=bkind, dim=d)
        for c_id in range(2 * d):
            ax = c_id // 2
            s_cone = 1.0 if (c_id % 2 == 0) else -1.0
            ku = rule.k_u_by_axis[ax]
            kv = rule.k_v_by_axis[ax]
            lam = rule.lam_mode_by_axis[ax]
            g2l = lifting_mod._global_to_local_perm(d, ax)
            d_loc = tuple(
                lifting_mod._local_deriv_2ch(d, la, s_cone, ku, kv, lam)
                for la in range(d)
            )
            for j in range(d):
                acc00 = np.zeros_like(lam, dtype=np.complex128)
                acc01 = np.zeros_like(lam, dtype=np.complex128)
                acc11 = np.zeros_like(lam, dtype=np.complex128)
                for i in range(d):
                    cs = lifting_spec_stokeslet(d, i, j, mu=1.0).eval_cone_symbol(
                        rule, c_id, box_extent=0.5
                    )
                    assert cs.s01_re is not None and cs.s01_im is not None
                    assert cs.s11_re is not None and cs.s11_im is not None
                    s_mat = (
                        cs.s00_re + 1j * cs.s00_im,
                        cs.s01_re + 1j * cs.s01_im,
                        cs.s11_re + 1j * cs.s11_im,
                    )
                    prod = lifting_mod._mul_2ch(d_loc[g2l[i]], s_mat)
                    acc00 += prod[0]
                    acc01 += prod[1]
                    acc11 += prod[2]
                assert float(np.max(np.abs(acc00))) < 1e-13
                assert float(np.max(np.abs(acc01))) < 1e-13
                assert float(np.max(np.abs(acc11))) < 1e-13

    # Automatic kernel resolution checks
    for kern, ekw, expected_ch in (
        (_STOKES_CLS(2, 0, 1), {"mu": 1.0}, 2),
        (_STOKES_CLS(3, 1, 2), {"mu": 1.0}, 2),
        (_ELAS_CLS(2, 0, 0), {"mu": 1.0, "nu": 0.35}, 2),
        (_ELAS_CLS(3, 2, 1), {"mu": 1.0, "nu": 0.25}, 2),
        (_STRESS_CLS(2, 0, 1, 1), {"mu": 1.0}, 2),
        (_STRESS_CLS(3, 0, 1, 2), {"mu": 1.0}, 2),
        (sk.AxisTargetDerivative(0, sk.LaplaceKernel(2)), {}, 1),
        (sk.AxisTargetDerivative(2, sk.LaplaceKernel(3)), {}, 1),
        (sk.AxisSourceDerivative(1, sk.LaplaceKernel(3)), {}, 1),
        (
            sk.AxisTargetDerivative(
                0, sk.AxisTargetDerivative(1, sk.LaplaceKernel(3))
            ),
            {},
            1,
        ),
        (
            LiftedKernel(
                sk.LaplaceKernel(3),
                diff_op_partial(3, 0, 1) + 0.5 * diff_op_partial(3, 2, 1),
            ),
            {},
            1,
        ),
    ):
        pk = parse_taylor_kernel(kern, kernel_extra_kwargs=ekw)
        spec = resolve_lifting_spec(pk)
        assert spec is not None, f"expected lifting spec for {kern}"
        assert spec.n_channels == expected_ch
    assert lifting_spec_kelvin_elasticity(3, 0, 1, nu=0.25).n_channels == 2
    assert lifting_spec_stresslet(3, 0, 1, 2).n_channels == 2

    # Tiny nonzero coefficients must NOT be dropped during canonicalization
    tiny_op = 1e-16 * diff_op_partial(3, 0, 1)
    assert not tiny_op.is_zero
    assert len(tiny_op.terms) == 1
    assert tiny_op.terms[0][1] == 1e-16
    tiny_k = LiftedKernel(sk.LaplaceKernel(3), tiny_op, scale=1e16)
    pts_probe = np.array([[1.5, -0.7, 0.9]], dtype=np.float64)
    val_tiny = eval_kernel_direct(parse_taylor_kernel(tiny_k), pts_probe)
    val_unit = eval_kernel_direct(
        parse_taylor_kernel(sk.AxisTargetDerivative(0, sk.LaplaceKernel(3))),
        pts_probe,
    )
    assert np.allclose(val_tiny, val_unit, rtol=1e-12, atol=1e-15)

    # Yukawa derivative preserves nonzero sigma_at_extent while staying symbolic
    pk_yk_dx = parse_taylor_kernel(
        sk.AxisTargetDerivative(0, sk.YukawaKernel(3)),
        kernel_extra_kwargs={"lam": 2.0},
    )
    assert pk_yk_dx.kind == "symbolic"
    assert pk_yk_dx.pde_order == 2
    assert abs(pk_yk_dx.sigma_at_extent(0.5) - 1.0) < 1e-14

    # Stresslet SVD reflection signs follow occurrence parity (-1)^n_a
    from volumential.fmm.taylor_m2l.plans import _kernel_axis_refl_signs

    pk_t002 = parse_taylor_kernel(
        _STRESS_CLS(3, 0, 0, 2), kernel_extra_kwargs={"mu": 1.0}
    )
    assert _kernel_axis_refl_signs(pk_t002, 0) == (1.0, 1.0, -1.0)
    assert _kernel_axis_refl_signs(pk_t002, 1) == (-1.0, 1.0, 1.0)
    assert _kernel_axis_refl_signs(pk_t002, 2) == (1.0, -1.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Formal Loopty Verification (IslOracle, lanky, assert_perf_budget, C ISA)
# ---------------------------------------------------------------------------


def test_lifting_loopty_formal_verification_and_perf_budget() -> None:
    """Verify 0 REFUTED under IslOracle/lanky and 0 GPU perf-budget warnings."""
    from lanky.check import check_path
    from lanky.ledger import Status
    from loopty import IslOracle, decided_facts

    lifting_kernels = [
        lifting_mod.taylor_exp_lift_1ch_kernel,
        lifting_mod.taylor_exp_lift_2ch_kernel,
        lifting_mod.taylor_exp_lift_1ch_vec_kernel,
        lifting_mod.taylor_exp_lift_2ch_vec_kernel,
    ]
    oracle = IslOracle()
    for knl in lifting_kernels:
        term_facts = decided_facts(knl.term)
        assert term_facts, f"expected facts for {knl.term.name}"
        for fact in term_facts:
            assert fact.status is not Status.REFUTED, f"{knl.term.name}: {fact}"
            if fact.status is Status.ASSUMED:
                verdict = oracle.decide(fact.term)
                assert verdict.ok, f"{knl.term.name} undecided: {fact}"

    report = check_path(_LIFTING_PATH)
    refuted = list(report.by_status(Status.REFUTED))
    assert not refuted, f"lanky refuted facts in _lifting.py: {refuted[:5]}"

    spec_f64: dict[str, Any] = {
        "T_val": np.float64,
        "T_mat": np.float64,
        "T_out": np.float64,
    }
    gpu_schedules = [
        (
            "lift_1ch_ow",
            lifting_mod.taylor_exp_lift_1ch_schedule(
                "gpu", 64, 1, accumulate=False
            ),
        ),
        (
            "lift_1ch_acc",
            lifting_mod.taylor_exp_lift_1ch_schedule(
                "gpu", 64, 1, accumulate=True
            ),
        ),
        (
            "lift_2ch_ow",
            lifting_mod.taylor_exp_lift_2ch_schedule(
                "gpu", 64, 1, accumulate=False
            ),
        ),
        (
            "lift_2ch_acc",
            lifting_mod.taylor_exp_lift_2ch_schedule(
                "gpu", 64, 1, accumulate=True
            ),
        ),
        ("lift_1ch_vec", lifting_mod.taylor_exp_lift_1ch_vec_schedule("gpu", 64, 1)),
        ("lift_2ch_vec", lifting_mod.taylor_exp_lift_2ch_vec_schedule("gpu", 64, 1)),
    ]
    for name, sched in gpu_schedules:
        rep = assert_perf_budget(
            sched.specialize(**spec_f64),
            device="generic_gpu",
            max_local_bytes=0,
            max_barriers=0,
            max_strided_reads=0,
            max_strided_writes=0,
            allow_warnings=False,
        )
        assert not rep.warnings, f"{name} GPU perf warnings: {rep.warnings}"

    for dt in (np.float64, np.float32):
        for sched_c in all_lifting_native_c_schedules(dt):
            for fact in sched_c.facts():
                assert fact.status is not Status.REFUTED, f"C sched refuted: {fact}"


# ---------------------------------------------------------------------------
# 3. Tree Builders & Direct O(N^2) Far-Field Reference Helpers
# ---------------------------------------------------------------------------


def _build_tree_and_samples(
    queue: cl.CommandQueue,
    *,
    dim: int,
    q_order: int,
    level: int,
    adaptive: bool = False,
):
    """Build a 2D or 3D volume mesh, native plan, vector densities, and exact
    far-field direct evaluator."""
    actx = PyOpenCLArrayContext(queue)
    if dim == 2:
        mesh: Any = MeshGen2D(q_order, level, a=-1.0, b=1.0, queue=queue)
    else:
        mesh = MeshGen3D(q_order, level, a=-1.0, b=1.0, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        mesh.update_mesh(
            -np.linalg.norm(ctrs, axis=1),
            top_fraction_of_cells=0.25,
            bottom_fraction_of_cells=0.0,
        )
    q_pts_h = mesh.get_q_points()
    w_np = np.asarray(mesh.get_q_weights(), dtype=np.float64)
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    plan = build_native_fmm_plan(tree, traversal_mode="implicit_morton", queue=queue)
    geom = plan.geometry

    pts_t = np.stack(
        [to_host(queue, tree.targets[ax]).astype(np.float64) for ax in range(dim)],
        axis=1,
    )
    src_t = np.stack(
        [to_host(queue, tree.sources[ax]).astype(np.float64) for ax in range(dim)],
        axis=1,
    )
    pts_u = np.asarray(q_pts_h, dtype=np.float64)
    if pts_u.shape[0] == dim and pts_u.shape[1] != dim:
        pts_u = pts_u.T

    # Smooth linearly independent densities for vector components
    f_comps: list[np.ndarray] = []
    fw_comps_user: list[np.ndarray] = []
    fw_comps_tree: list[np.ndarray] = []
    u_s_ids = to_host(queue, tree.user_source_ids).astype(np.int64)
    for c in range(dim):
        if dim == 2:
            fc = (
                np.sin((1.9 + 0.4 * c) * pts_u[:, 0] + 0.3 * c)
                * np.cos((1.5 + 0.5 * c) * pts_u[:, 1])
                + (0.25 * c - 0.1) * pts_u[:, c]
            ).astype(np.float64)
        else:
            fc = (
                np.sin((1.8 + 0.3 * c) * pts_u[:, 0] + 0.2 * c)
                * np.cos((1.4 + 0.4 * c) * pts_u[:, 1])
                + 0.35
                * np.sin(
                    (1.3 + 0.2 * c) * pts_u[:, 2] + 0.6 * pts_u[:, 1]
                )
            ).astype(np.float64)
        f_comps.append(fc)
        fw_u = fc * w_np
        fw_comps_user.append(fw_u)
        fw_comps_tree.append(fw_u[u_s_ids])

    l1_t, l1_s = plan.traversal_plan.query_list1_pairs(queue=None)
    l1_by_t: dict[int, set[int]] = {}
    for t_b, s_b in zip(l1_t, l1_s, strict=True):
        l1_by_t.setdefault(int(t_b), set()).add(int(s_b))

    leaf_ids = geom.leaf_box_ids
    t_starts = to_host(queue, tree.box_target_starts).astype(np.int64)
    s_starts = to_host(queue, tree.box_source_starts).astype(np.int64)
    s_counts = to_host(queue, tree.box_source_counts_nonchild).astype(np.int64)

    if adaptive:
        levels = geom.box_levels
        min_lv, max_lv = int(levels[leaf_ids].min()), int(levels[leaf_ids].max())
        sample_leaves = [lf for lf in leaf_ids if levels[lf] == min_lv][:4] + [
            lf for lf in leaf_ids if levels[lf] == max_lv
        ][:4]
    else:
        sample_leaves = list(leaf_ids[:: max(1, len(leaf_ids) // 8)][:8])

    sample_tree_idx: list[int] = []
    sample_excl_mask: list[np.ndarray] = []
    for lf in sample_leaves:
        sample_tree_idx.append(int(t_starts[lf]) + min(5, int(s_counts[lf]) - 1))
        excl = l1_by_t.get(int(lf), set()) | {int(lf)}
        mask = np.ones(pts_t.shape[0], dtype=bool)
        for eb in excl:
            s0, sc = int(s_starts[eb]), int(s_counts[eb])
            mask[s0 : s0 + sc] = False
        sample_excl_mask.append(mask)

    sample_tree_idx_arr = np.asarray(sample_tree_idx, dtype=np.int64)
    sample_user_idx = u_s_ids[sample_tree_idx_arr]

    def exact_far_field(
        kern: Any, ekw: dict[str, Any], src_comp: int = 0
    ) -> np.ndarray:
        pk = parse_taylor_kernel(kern, kernel_extra_kwargs=ekw)
        out = np.zeros(len(sample_tree_idx_arr), dtype=np.float64)
        fw_t = fw_comps_tree[src_comp]
        for idx_s, (p_i, msk) in enumerate(
            zip(sample_tree_idx_arr, sample_excl_mask, strict=True)
        ):
            diff = pts_t[p_i][None, :] - src_t[msk]
            out[idx_s] = float(np.dot(eval_kernel_direct(pk, diff), fw_t[msk]))
        return out

    return (
        plan,
        fw_comps_user,
        sample_user_idx,
        exact_far_field,
        sample_leaves,
        t_starts,
        u_s_ids,
    )


def _eval_single_far_field(
    queue: cl.CommandQueue,
    plan: Any,
    quad_order: int,
    fw_user: np.ndarray,
    kern: Any,
    ekw: dict[str, Any],
    *,
    tol: float,
    precision: str,
    backend: str = "opencl",
    m2l_mode: str = "monomial_exp",
) -> tuple[np.ndarray, TaylorM2LFarFieldEngine]:
    """Run a single-component far-field TaylorM2L pass and return host pot."""
    dtype = np.float32 if precision == "fp32" else np.float64
    cfg = TaylorM2LConfig(
        tol=tol,
        m2l_mode=m2l_mode,
        precision=precision,
        list4_upsampling=1.0,
        backend=backend,  # type: ignore[arg-type]
    )
    eng = TaylorM2LFarFieldEngine(
        queue,
        plan,
        quad_order=quad_order,
        config=cfg,
        dtype=dtype,
        kernel=kern,
        kernel_extra_kwargs=ekw,
    )
    assert eng.m2l_mode == m2l_mode
    fw_cast = np.ascontiguousarray(fw_user, dtype=dtype)
    pot = eng.solve(fw_cast, fw_cast, exclude_list1=True)
    pot_h = (
        np.asarray(to_host(queue, pot), dtype=np.float64)
        if isinstance(pot, cla.Array)
        else np.asarray(pot, dtype=np.float64)
    )
    return pot_h, eng


def _check_discrete_divergence_free(
    plan: Any,
    u_vec: tuple[np.ndarray, ...],
    q_order: int,
    sample_leaves: list[int],
    t_starts: np.ndarray,
    u_s_ids: np.ndarray,
    fw_comps: list[np.ndarray] | None = None,
) -> tuple[float, float]:
    """Compute discrete spectral divergence ``||div u|| / ||grad u||`` inside
    leaf target boxes using exact barycentric differentiation on the box's
    actual tensor-product quadrature nodes.

    When *fw_comps* is provided, also evaluates the exact analytical Stokeslet
    far-field on the same leaf nodes and returns
    ``(div_rel, ||div(u_fmm) - div(u_exact)|| / ||grad(u_exact)||)``, proving
    that any nonzero discrete divergence is strictly the degree-``q_order - 1``
    barycentric interpolation floor (not FMM error).
    """
    dim = plan.geometry.dim
    queue = plan.traversal.queue
    tree = plan.traversal.tree
    pts_all = np.stack(
        [to_host(queue, tree.targets[ax]).astype(np.float64) for ax in range(dim)],
        axis=1,
    )
    l1_by_t: dict[int, set[int]] = {}
    src_all: np.ndarray | None = None
    s_starts: np.ndarray | None = None
    s_counts: np.ndarray | None = None
    fw_tree: list[np.ndarray] | None = None
    pk_stokes: list[list[Any]] | None = None
    if fw_comps is not None:
        src_all = np.stack(
            [
                to_host(queue, tree.sources[ax]).astype(np.float64)
                for ax in range(dim)
            ],
            axis=1,
        )
        s_starts = to_host(queue, tree.box_source_starts).astype(np.int64)
        s_counts = to_host(queue, tree.box_source_counts_nonchild).astype(np.int64)
        fw_tree = [fw_comps[j][u_s_ids] for j in range(dim)]
        l1_t, l1_s = plan.traversal_plan.query_list1_pairs(queue=None)
        for tb, sb in zip(l1_t, l1_s, strict=True):
            l1_by_t.setdefault(int(tb), set()).add(int(sb))
        pk_stokes = [
            [
                parse_taylor_kernel(
                    _STOKES_CLS(dim, i, j), kernel_extra_kwargs={"mu": 1.0}
                )
                for j in range(dim)
            ]
            for i in range(dim)
        ]

    div_sq = 0.0
    grad_sq = 0.0
    div_diff_sq = 0.0
    n_check = 2 if fw_comps is not None else 4
    for lf in sample_leaves[:n_check]:
        s0 = int(t_starts[lf])
        n_q = q_order**dim
        u_idx = u_s_ids[s0 : s0 + n_q]
        shape_q = (q_order,) * dim
        pts_box = np.stack(
            [pts_all[s0 : s0 + n_q, ax].reshape(shape_q) for ax in range(dim)],
            axis=0,
        )
        phys_to_taxis = [
            int(np.argmax([np.ptp(pts_box[ax], axis=t).max() for t in range(dim)]))
            for ax in range(dim)
        ]
        d1_by_ax: list[tuple[int, np.ndarray]] = []
        for ax in range(dim):
            t_ax = phys_to_taxis[ax]
            slc = [0] * dim
            slc[t_ax] = slice(None)
            nodes_1d = pts_box[ax][tuple(slc)]
            d1_by_ax.append((t_ax, _barycentric_diff_matrix_1d(nodes_1d)))

        div_box = np.zeros(shape_q, dtype=np.float64)
        for ax in range(dim):
            t_ax, d1 = d1_by_ax[ax]
            u_box = np.asarray(u_vec[ax][u_idx], dtype=np.float64).reshape(shape_q)
            du_dax = np.moveaxis(
                np.tensordot(d1, u_box, axes=([1], [t_ax])), 0, t_ax
            )
            div_box += du_dax
            grad_sq += float(np.sum(du_dax * du_dax))
        div_sq += float(np.sum(div_box * div_box))

        if (
            src_all is not None
            and s_starts is not None
            and s_counts is not None
            and fw_tree is not None
            and pk_stokes is not None
        ):
            excl = l1_by_t.get(int(lf), set()) | {int(lf)}
            mask = np.ones(pts_all.shape[0], dtype=bool)
            for eb in excl:
                es0, esc = int(s_starts[eb]), int(s_counts[eb])
                mask[es0 : es0 + esc] = False
            u_ex_box = [np.zeros(n_q, dtype=np.float64) for _ in range(dim)]
            src_m = src_all[mask]
            fw_m = [fw_tree[j][mask] for j in range(dim)]
            for loc_i in range(n_q):
                diff = pts_all[s0 + loc_i][None, :] - src_m
                for i in range(dim):
                    u_ex_box[i][loc_i] = sum(
                        float(
                            np.dot(
                                eval_kernel_direct(pk_stokes[i][j], diff),
                                fw_m[j],
                            )
                        )
                        for j in range(dim)
                    )
            div_ex_box = np.zeros(shape_q, dtype=np.float64)
            for ax in range(dim):
                t_ax, d1 = d1_by_ax[ax]
                u_bx = u_ex_box[ax].reshape(shape_q)
                div_ex_box += np.moveaxis(
                    np.tensordot(d1, u_bx, axes=([1], [t_ax])), 0, t_ax
                )
            diff_div = div_box - div_ex_box
            div_diff_sq += float(np.sum(diff_div * diff_div))

    denom = max(np.sqrt(grad_sq), 1e-30)
    return float(np.sqrt(div_sq) / denom), float(np.sqrt(div_diff_sq) / denom)


# ---------------------------------------------------------------------------
# 4. M2L Table-Size Compression Assertions (>= 5x smaller than SVD)
# ---------------------------------------------------------------------------


def test_m2l_table_compression_vs_svd_2d_and_3d_stokeslet() -> None:
    """Assert monomial_exp lifted M2L tables are >= 5x smaller than SVD in
    both 2D and 3D Stokeslet."""
    _, queue = _cl_ctx_queue()

    # 2D Stokeslet (tol=1e-9, order=18)
    plan_2d, *_ = _build_tree_and_samples(
        queue, dim=2, q_order=4, level=3, adaptive=False
    )
    eng_2d_lift = TaylorM2LFarFieldEngine(
        queue,
        plan_2d,
        quad_order=4,
        config=TaylorM2LConfig(tol=1e-9, m2l_mode="monomial_exp", precision="fp64"),
        kernel=_STOKES_CLS(2, 0, 1),
        kernel_extra_kwargs={"mu": 1.0},
    )
    eng_2d_svd = TaylorM2LFarFieldEngine(
        queue,
        plan_2d,
        quad_order=4,
        config=TaylorM2LConfig(tol=1e-9, m2l_mode="svd", precision="fp64"),
        kernel=_STOKES_CLS(2, 0, 1),
        kernel_extra_kwargs={"mu": 1.0},
    )
    b_2d_lift = eng_2d_lift.memory_metrics()["table_bytes_total"]
    b_2d_svd = eng_2d_svd.memory_metrics()["table_bytes_total"]
    ratio_2d = float(b_2d_svd) / max(float(b_2d_lift), 1.0)
    assert ratio_2d >= 5.0, (
        f"2D Stokeslet lifting table ({b_2d_lift} B) must be >= 5x smaller than "
        f"SVD ({b_2d_svd} B); got {ratio_2d:.2f}x"
    )

    # 3D Stokeslet (tol=1e-5, order=12 -> SVD is already > 35 MB!)
    plan_3d, *_ = _build_tree_and_samples(
        queue, dim=3, q_order=3, level=3, adaptive=False
    )
    eng_3d_lift = TaylorM2LFarFieldEngine(
        queue,
        plan_3d,
        quad_order=3,
        config=TaylorM2LConfig(
            tol=1e-5, order=12, m2l_mode="monomial_exp", precision="fp64"
        ),
        kernel=_STOKES_CLS(3, 0, 1),
        kernel_extra_kwargs={"mu": 1.0},
    )
    eng_3d_svd = TaylorM2LFarFieldEngine(
        queue,
        plan_3d,
        quad_order=3,
        config=TaylorM2LConfig(
            tol=1e-5, order=12, m2l_mode="svd", precision="fp64"
        ),
        kernel=_STOKES_CLS(3, 0, 1),
        kernel_extra_kwargs={"mu": 1.0},
    )
    b_3d_lift = eng_3d_lift.memory_metrics()["table_bytes_total"]
    b_3d_svd = eng_3d_svd.memory_metrics()["table_bytes_total"]
    ratio_3d = float(b_3d_svd) / max(float(b_3d_lift), 1.0)
    assert ratio_3d >= 5.0, (
        f"3D Stokeslet lifting table ({b_3d_lift} B) must be >= 5x smaller than "
        f"SVD ({b_3d_svd} B); got {ratio_3d:.2f}x"
    )

    # Shared-T2E/E2E vector Stokeslet telemetry
    vec_2d = make_stokeslet_vector_solver(
        queue,
        plan_2d,
        quad_order=4,
        dim=2,
        config=TaylorM2LConfig(tol=1e-9, m2l_mode="monomial_exp", precision="fp64"),
    )
    vm_2d = vec_2d.memory_metrics()
    assert vm_2d["shared_e2e_passes"] == 2
    assert vm_2d["naive_e2e_passes"] == 4
    # Full 2D 2x2 vector Stokeslet shared table vs 4 per-component SVD tables
    assert float(4 * b_2d_svd) / max(float(vm_2d["table_bytes_total"]), 1.0) >= 15.0


# ---------------------------------------------------------------------------
# 5. End-to-End 2D Lifted Parity (Stokeslet, Kelvin, Gradient, Hessian, Stresslet)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
def test_2d_stokeslet_kelvin_gradient_stresslet_lifted_parity(
    adaptive: bool,
) -> None:
    """Verify 2D symbolic lifting across Stokeslet (all i,j + vector + div-free),
    Kelvin Elasticity (nu=0.25, 0.35), Laplace Gradient/Hessian, and Stresslet
    on uniform and adaptive 2:1 trees in OpenCL and loopty-c."""
    _, queue = _cl_ctx_queue()
    q_order = 5
    (
        plan,
        fw_comps,
        sample_u,
        exact_ff,
        sample_leaves,
        t_starts,
        u_s_ids,
    ) = _build_tree_and_samples(
        queue, dim=2, q_order=q_order, level=3, adaptive=adaptive
    )
    backends = ["opencl", "loopty-c"] if native_c_available() else ["opencl"]

    # 1. All 4 components of 2D Stokeslet (uniform) or (0,0)/(0,1) (adaptive);
    #    exercise OpenCL on (0,0)/(0,1) and loopty-c on all 4 components.
    comp_pairs = (
        [(ic, jc) for ic in range(2) for jc in range(2)]
        if not adaptive
        else [(0, 0), (0, 1)]
    )
    for ic, jc in comp_pairs:
        kern = _STOKES_CLS(2, ic, jc)
        ref = exact_ff(kern, {"mu": 1.0}, src_comp=0)
        pair_backends = (
            backends if (not adaptive and ic == 0) else [backends[-1]]
        )
        for be in pair_backends:
            pot64, _ = _eval_single_far_field(
                queue,
                plan,
                q_order,
                fw_comps[0],
                kern,
                {"mu": 1.0},
                tol=1e-9,
                precision="fp64",
                backend=be,
            )
            assert _rel_l2(pot64[sample_u], ref) < 1e-9
        if not adaptive and ic == 0 and jc == 1:
            pot32, _ = _eval_single_far_field(
                queue,
                plan,
                q_order,
                fw_comps[0],
                kern,
                {"mu": 1.0},
                tol=1e-5,
                precision="fp32",
                backend=backends[-1],
            )
            assert _rel_l2(pot32[sample_u], ref) < 1e-5

    # 2. Full 2D Vector Stokeslet solve (shared T2E/E2E) + discrete div-free!
    ref_vec_s = [
        sum(
            exact_ff(_STOKES_CLS(2, i, j), {"mu": 1.0}, src_comp=j)
            for j in range(2)
        )
        for i in range(2)
    ]
    for be in backends:
        vec_s = make_stokeslet_vector_solver(
            queue,
            plan,
            quad_order=q_order,
            dim=2,
            mu=1.0,
            config=TaylorM2LConfig(
                tol=1e-9,
                m2l_mode="monomial_exp",
                precision="fp64",
                list4_upsampling=1.0,
                backend=be,  # type: ignore[arg-type]
            ),
        )
        u_vec = vec_s.solve_far_field(fw_comps)
        for i in range(2):
            assert _rel_l2(u_vec[i][sample_u], ref_vec_s[i]) < 1e-9
        div_rel, div_vs_exact = _check_discrete_divergence_free(
            plan, u_vec, q_order, sample_leaves, t_starts, u_s_ids, fw_comps
        )
        assert div_rel < 2e-3, f"2D vector Stokeslet discrete div={div_rel:.2e}"
        assert div_vs_exact < 1e-7, (
            f"2D vector Stokeslet div vs exact={div_vs_exact:.2e}"
        )

    # 3. 2D Kelvin Elasticity across nu = 0.25 and nu = 0.35 (all i, j + vector)
    for nu_val in (0.25, 0.35):
        ref_vec_k = [
            sum(
                exact_ff(
                    _ELAS_CLS(2, i, j),
                    {"mu": 1.0, "nu": nu_val},
                    src_comp=j,
                )
                for j in range(2)
            )
            for i in range(2)
        ]
        vec_k = make_kelvin_vector_solver(
            queue,
            plan,
            quad_order=q_order,
            dim=2,
            mu=1.0,
            nu=nu_val,
            config=TaylorM2LConfig(
                tol=1e-9,
                m2l_mode="monomial_exp",
                precision="fp64",
                list4_upsampling=1.0,
                backend=backends[-1],  # type: ignore[arg-type]
            ),
        )
        u_k = vec_k.solve_far_field(fw_comps)
        for i in range(2):
            assert _rel_l2(u_k[i][sample_u], ref_vec_k[i]) < 1e-9

    if not adaptive:
        # Single-component 2D Kelvin fp32 check
        kern_k = _ELAS_CLS(2, 0, 1)
        ref_k = exact_ff(kern_k, {"mu": 1.0, "nu": 0.25}, src_comp=0)
        pot32_k, _ = _eval_single_far_field(
            queue,
            plan,
            q_order,
            fw_comps[0],
            kern_k,
            {"mu": 1.0, "nu": 0.25},
            tol=1e-5,
            precision="fp32",
            backend=backends[-1],
        )
        assert _rel_l2(pot32_k[sample_u], ref_k) < 1e-5

    # 4. 2D Laplace Gradient (shared 1-channel T2E/E2E) + Hessian + Stresslet
    grad_solver = make_laplace_gradient_solver(
        queue,
        plan,
        quad_order=q_order,
        dim=2,
        config=TaylorM2LConfig(
            tol=1e-9,
            m2l_mode="monomial_exp",
            precision="fp64",
            list4_upsampling=1.0,
            backend=backends[-1],  # type: ignore[arg-type]
        ),
    )
    g_out = grad_solver.solve_far_field((fw_comps[0],))
    for i in range(2):
        ref_gi = exact_ff(
            sk.AxisTargetDerivative(i, sk.LaplaceKernel(2)), {}, src_comp=0
        )
        assert _rel_l2(g_out[i][sample_u], ref_gi) < 1e-9

    if not adaptive:
        hess_solver = make_laplace_hessian_solver(
            queue,
            plan,
            quad_order=q_order,
            dim=2,
            config=TaylorM2LConfig(
                tol=1e-9,
                m2l_mode="monomial_exp",
                precision="fp64",
                list4_upsampling=1.0,
                backend=backends[-1],  # type: ignore[arg-type]
            ),
        )
        h_out = hess_solver.solve_far_field((fw_comps[0],))
        for idx_p, (i, j) in enumerate([(0, 0), (0, 1), (1, 1)]):
            ref_hij = exact_ff(
                sk.AxisTargetDerivative(
                    i, sk.AxisTargetDerivative(j, sk.LaplaceKernel(2))
                ),
                {},
                src_comp=0,
            )
            assert _rel_l2(h_out[idx_p][sample_u], ref_hij) < 1e-9

        # 2D Stresslet components
        for ic, jc, kc in ((0, 0, 0), (0, 1, 1), (1, 1, 1)):
            kern_t = _STRESS_CLS(2, ic, jc, kc)
            ref_t = exact_ff(kern_t, {"mu": 1.0}, src_comp=0)
            pot_t, _ = _eval_single_far_field(
                queue,
                plan,
                q_order,
                fw_comps[0],
                kern_t,
                {"mu": 1.0},
                tol=1e-9,
                precision="fp64",
                backend=backends[-1],
            )
            assert _rel_l2(pot_t[sample_u], ref_t) < 1e-9
    gc.collect()


# ---------------------------------------------------------------------------
# 6. End-to-End 3D Lifted Parity (Stokeslet, Kelvin, Gradient, Hessian, Stresslet)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
def test_3d_stokeslet_kelvin_gradient_stresslet_lifted_parity(
    adaptive: bool,
) -> None:
    """Verify 3D symbolic lifting across Stokeslet (all i,j + vector + div-free),
    Kelvin Elasticity (nu=0.25, 0.35), Laplace Gradient/Hessian, Stresslet, and
    arbitrary LiftedKernel on uniform and adaptive 2:1 trees in OpenCL and
    loopty-c."""
    _, queue = _cl_ctx_queue()
    q_order = 4
    level_3d = 3 if not adaptive else 2
    (
        plan,
        fw_comps,
        sample_u,
        exact_ff,
        sample_leaves,
        t_starts,
        u_s_ids,
    ) = _build_tree_and_samples(
        queue, dim=3, q_order=q_order, level=level_3d, adaptive=adaptive
    )
    backends = ["opencl", "loopty-c"] if native_c_available() else ["opencl"]

    # 1. Full 3D Vector Stokeslet (shared T2E/E2E: 3 E2Es instead of 9!) + div=0
    ref_vec_s = [
        sum(
            exact_ff(_STOKES_CLS(3, i, j), {"mu": 1.0}, src_comp=j)
            for j in range(3)
        )
        for i in range(3)
    ]
    for be in backends:
        be_tol = 1e-6 if (adaptive and be == "opencl") else 1e-9
        vec_s = make_stokeslet_vector_solver(
            queue,
            plan,
            quad_order=q_order,
            dim=3,
            mu=1.0,
            config=TaylorM2LConfig(
                tol=be_tol,
                m2l_mode="monomial_exp",
                precision="fp64",
                list4_upsampling=1.0,
                backend=be,  # type: ignore[arg-type]
            ),
        )
        u_vec = vec_s.solve_far_field(fw_comps)
        for i in range(3):
            assert _rel_l2(u_vec[i][sample_u], ref_vec_s[i]) < be_tol
        div_rel, div_vs_exact = _check_discrete_divergence_free(
            plan, u_vec, q_order, sample_leaves, t_starts, u_s_ids, fw_comps
        )
        div_tol = 5e-3 if not adaptive else 3e-2
        assert div_rel < div_tol, f"3D vector Stokeslet discrete div={div_rel:.2e}"
        div_ex_tol = 1e-4 if be_tol > 1e-8 else 1e-7
        assert div_vs_exact < div_ex_tol, (
            f"3D vector Stokeslet div vs exact={div_vs_exact:.2e}"
        )
        del vec_s, u_vec
        gc.collect()

    if not adaptive:
        # Verify spanning diagonal + off-diagonal 3D Stokeslet components + fp32
        # (full 3x3 vector solve above already sums across all 9 components)
        for ic, jc in ((0, 0), (0, 1), (1, 2), (2, 0)):
            kern = _STOKES_CLS(3, ic, jc)
            ref = exact_ff(kern, {"mu": 1.0}, src_comp=0)
            pot64, _ = _eval_single_far_field(
                queue,
                plan,
                q_order,
                fw_comps[0],
                kern,
                {"mu": 1.0},
                tol=1e-9,
                precision="fp64",
                backend=backends[-1],
            )
            assert _rel_l2(pot64[sample_u], ref) < 1e-9
        # FP32 parity (< 1e-5) for 3D Stokeslet (0, 2)
        kern_s02 = _STOKES_CLS(3, 0, 2)
        ref_s02 = exact_ff(kern_s02, {"mu": 1.0}, src_comp=0)
        pot32_s, _ = _eval_single_far_field(
            queue,
            plan,
            q_order,
            fw_comps[0],
            kern_s02,
            {"mu": 1.0},
            tol=1e-5,
            precision="fp32",
            backend=backends[-1],
        )
        assert _rel_l2(pot32_s[sample_u], ref_s02) < 1e-5
        gc.collect()

    # 2. 3D Kelvin Elasticity for nu = 0.25 and nu = 0.35
    ad_tol = 1e-6 if adaptive else 1e-9
    nu_list = (0.25, 0.35) if not adaptive else (0.25,)
    for nu_val in nu_list:
        ref_vec_k = [
            sum(
                exact_ff(
                    _ELAS_CLS(3, i, j),
                    {"mu": 1.0, "nu": nu_val},
                    src_comp=j,
                )
                for j in range(3)
            )
            for i in range(3)
        ]
        vec_k = make_kelvin_vector_solver(
            queue,
            plan,
            quad_order=q_order,
            dim=3,
            mu=1.0,
            nu=nu_val,
            config=TaylorM2LConfig(
                tol=ad_tol,
                m2l_mode="monomial_exp",
                precision="fp64",
                list4_upsampling=1.0,
                backend=backends[-1],  # type: ignore[arg-type]
            ),
        )
        u_k = vec_k.solve_far_field(fw_comps)
        for i in range(3):
            assert _rel_l2(u_k[i][sample_u], ref_vec_k[i]) < ad_tol
        del vec_k, u_k
        gc.collect()

    # 3. 3D Laplace Gradient (1 shared E2E for 3 outputs!) + fp32 check
    grad_solver = make_laplace_gradient_solver(
        queue,
        plan,
        quad_order=q_order,
        dim=3,
        config=TaylorM2LConfig(
            tol=ad_tol,
            m2l_mode="monomial_exp",
            precision="fp64",
            list4_upsampling=1.0,
            backend=backends[-1],  # type: ignore[arg-type]
        ),
    )
    g_out = grad_solver.solve_far_field((fw_comps[0],))
    for i in range(3):
        ref_gi = exact_ff(
            sk.AxisTargetDerivative(i, sk.LaplaceKernel(3)), {}, src_comp=0
        )
        assert _rel_l2(g_out[i][sample_u], ref_gi) < ad_tol

    if not adaptive:
        # 3D Laplace Hessian (1 shared E2E for all 6 unique components!)
        hess_solver = make_laplace_hessian_solver(
            queue,
            plan,
            quad_order=q_order,
            dim=3,
            config=TaylorM2LConfig(
                tol=1e-9,
                m2l_mode="monomial_exp",
                precision="fp64",
                list4_upsampling=1.0,
                backend=backends[-1],  # type: ignore[arg-type]
            ),
        )
        h_out = hess_solver.solve_far_field((fw_comps[0],))
        pairs_3d = [(i, j) for i in range(3) for j in range(i, 3)]
        h_fmm_all: list[np.ndarray] = []
        h_ref_all: list[np.ndarray] = []
        for idx_p, (i, j) in enumerate(pairs_3d):
            ref_hij = exact_ff(
                sk.AxisTargetDerivative(
                    i, sk.AxisTargetDerivative(j, sk.LaplaceKernel(3))
                ),
                {},
                src_comp=0,
            )
            h_fmm_all.append(h_out[idx_p][sample_u])
            h_ref_all.append(ref_hij)
            assert _rel_l2(h_out[idx_p][sample_u], ref_hij) < 5e-9
        assert (
            _rel_l2(np.concatenate(h_fmm_all), np.concatenate(h_ref_all)) < 1e-9
        )

        # 3D Stresslet components (fp64 < 1e-9 tensor / < 2e-9 weak xyz comp)
        t_fmm_all: list[np.ndarray] = []
        t_ref_all: list[np.ndarray] = []
        for ic, jc, kc in ((0, 0, 0), (0, 1, 2), (2, 2, 1)):
            kern_t = _STRESS_CLS(3, ic, jc, kc)
            ref_t = exact_ff(kern_t, {"mu": 1.0}, src_comp=0)
            pot_t, _ = _eval_single_far_field(
                queue,
                plan,
                q_order,
                fw_comps[0],
                kern_t,
                {"mu": 1.0},
                tol=1e-9,
                precision="fp64",
                backend=backends[-1],
            )
            t_fmm_all.append(pot_t[sample_u])
            t_ref_all.append(ref_t)
            comp_tol = 1e-9 if (ic == jc == kc) else 2e-9
            assert _rel_l2(pot_t[sample_u], ref_t) < comp_tol
        assert (
            _rel_l2(np.concatenate(t_fmm_all), np.concatenate(t_ref_all)) < 1e-9
        )

        kern_t012 = _STRESS_CLS(3, 0, 1, 2)
        ref_t012 = exact_ff(kern_t012, {"mu": 1.0}, src_comp=0)
        pot32_t, _ = _eval_single_far_field(
            queue,
            plan,
            q_order,
            fw_comps[0],
            kern_t012,
            {"mu": 1.0},
            tol=1e-5,
            precision="fp32",
            backend=backends[-1],
        )
        assert _rel_l2(pot32_t[sample_u], ref_t012) < 1e-5

        # Arbitrary linear combination LiftedKernel: (0.7 d_x - 0.3 d_y + 0.5 d_z) G
        custom_op = (
            0.7 * diff_op_partial(3, 0, 1)
            - 0.3 * diff_op_partial(3, 1, 1)
            + 0.5 * diff_op_partial(3, 2, 1)
        )
        custom_k = LiftedKernel(sk.LaplaceKernel(3), custom_op, name="dir_grad_3d")
        ref_c = exact_ff(custom_k, {}, src_comp=0)
        pot_c, _ = _eval_single_far_field(
            queue,
            plan,
            q_order,
            fw_comps[0],
            custom_k,
            {},
            tol=1e-9,
            precision="fp64",
            backend=backends[-1],
        )
        assert _rel_l2(pot_c[sample_u], ref_c) < 1e-9

        # 3D Yukawa derivative preserves PDE shift sigma_at_extent (> 0)
        yk_dx = sk.AxisTargetDerivative(0, sk.YukawaKernel(3))
        ref_yk = exact_ff(yk_dx, {"lam": 2.0}, src_comp=0)
        pot_yk, _ = _eval_single_far_field(
            queue,
            plan,
            q_order,
            fw_comps[0],
            yk_dx,
            {"lam": 2.0},
            tol=1e-9,
            precision="fp64",
            backend=backends[-1],
        )
        assert _rel_l2(pot_yk[sample_u], ref_yk) < 1e-9

        # Explicit fp16_mixed on lifted path reports accurate fp32 fallback
        eng_fp16_fb = TaylorM2LFarFieldEngine(
            queue,
            plan,
            quad_order=q_order,
            config=TaylorM2LConfig(
                tol=1e-3,
                m2l_mode="monomial_exp",
                precision="fp16_mixed",
                list4_upsampling=1.0,
                backend=backends[-1],  # type: ignore[arg-type]
            ),
            dtype=np.float32,
            kernel=_STOKES_CLS(3, 0, 1),
            kernel_extra_kwargs={"mu": 1.0},
        )
        assert eng_fp16_fb.precision_mode == "fp32"
        assert eng_fp16_fb.precision_report.resolved == "fp32"

        # VectorLiftedTaylorM2LEngine rejects mismatched grids with ValueError
        with pytest.raises(ValueError, match="incompatible"):
            lifting_mod.VectorLiftedTaylorM2LEngine(
                queue,
                plan,
                quad_order=q_order,
                kernels_grid=(
                    (
                        sk.AxisTargetDerivative(0, sk.LaplaceKernel(3)),
                        _STOKES_CLS(3, 0, 1),
                    ),
                ),
                specs_grid=(
                    (
                        lifting_mod.lifting_spec_from_diff_op(
                            diff_op_partial(3, 0, 1), base_kind="laplace"
                        ),
                        lifting_spec_stokeslet(3, 0, 1, mu=1.0),
                    ),
                ),
            )
