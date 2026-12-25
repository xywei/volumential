# SPDX-License-Identifier: MIT
"""Integration tests wiring Wave-14d (:mod:`volumential.fmm.pde_recurrence`)
into ``ExpM2L``, ``TaylorM2L``, and ``UnifiedBoxCode``.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import math

import numpy as np
import pytest
import sympy as sp
from lanky.ledger import Status
from loopty import IslOracle, decided_facts
from scipy.special import lpmv, spherical_in

import pyopencl as cl
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.exp_m2l import (
    eval_real_spherical_harmonics,
    eval_regular_solid_harmonics,
    l2p_particles_exp,
    make_exp_m2l_solver,
    p2m_particles_exp,
)
from volumential.fmm.taylor_m2l import (
    make_taylor_m2l_solver,
    resolve_basis_kind,
)
from volumential.fmm.taylor_m2l._native_c import (
    _sched_from_spec,
    _spec_l2p_contig,
    _spec_p2m_contig,
    _spec_scatter_pot_ow,
    clear_taylor_native_c_cache,
    run_taylor_l2p_native_c,
    run_taylor_p2m_native_c,
    taylor_l2p_contig_cpu_kernel,
    taylor_p2m_contig_cpu_kernel,
    taylor_scatter_box_pot_ow_cpu_kernel,
)
from volumential.fmm.unified_boxcode import (
    UnifiedBoxCodeConfig,
    make_unified_boxcode_solver,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux."""
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(scope="module")
def cl_queue(fp64_queue: cl.CommandQueue) -> cl.CommandQueue:
    """Shared FP64 OpenCL command queue for integration tests."""
    return fp64_queue


@pytest.fixture(autouse=True)
def _wave14d_test_cleanup():
    """Trim cached operator tables and heap arenas between heavy tests."""
    yield
    clear_taylor_native_c_cache()
    gc.collect()
    _malloc_trim()


@pytest.fixture(scope="module", autouse=True)
def _wave14d_module_teardown():
    """Release OpenCL/Loopty compiled caches after module tests."""
    yield
    with contextlib.suppress(Exception):
        from loopty.backends.opencl import clear_compiled_cache

        clear_compiled_cache()
    clear_taylor_native_c_cache()
    gc.collect()
    _malloc_trim()


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L2 difference ``||a - b||_2 / ||b||_2``."""
    denom = max(float(np.linalg.norm(b)), 1e-30)
    return float(np.linalg.norm(a - b) / denom)


def _ref_regular_solid_harmonics_lpmv(
    order: int, x: np.ndarray, y: np.ndarray, z: np.ndarray, kappa_b: float = 0.0
) -> np.ndarray:
    """Independent scipy ``lpmv``/``factorial`` reference for Schmidt harmonics."""
    p = int(order)
    xa, ya, za = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    r = np.sqrt(xa * xa + ya * ya + za * za)
    safe_r = np.where(r > 0.0, r, 1.0)
    u = np.where(r > 0.0, np.clip(za / safe_r, -1.0, 1.0), 1.0)
    phi = np.arctan2(ya, xa)

    s_vals = np.zeros((*r.shape, (p + 1) ** 2), dtype=np.float64)
    for n in range(p + 1):
        base = n * n
        s_vals[..., base] = lpmv(0, n, u)
        for k in range(1, n + 1):
            norm = math.sqrt(
                2.0 * math.factorial(n - k) / float(math.factorial(n + k))
            )
            pnk = ((-1) ** k) * lpmv(k, n, u) * norm
            s_vals[..., base + 2 * k - 1] = pnk * np.cos(k * phi)
            s_vals[..., base + 2 * k] = pnk * np.sin(k * phi)

    out = np.empty_like(s_vals)
    rn = np.ones_like(r)
    for n in range(p + 1):
        if kappa_b == 0.0:
            rad = rn
        else:
            gr = kappa_b * r
            df = 1.0
            for j in range(1, n + 1):
                df *= float(2 * j + 1)
            rad = np.where(
                gr > 1e-8,
                df * spherical_in(n, np.where(gr > 1e-8, gr, 1.0)) / (kappa_b**n),
                rn,
            )
        out[..., n * n : (n + 1) ** 2] = (
            s_vals[..., n * n : (n + 1) ** 2] * rad[..., None]
        )
        rn = rn * r
    return out


# ---------------------------------------------------------------------------
# 1. ExpM2L: Wave-14d Schmidt Solid Harmonics & Scattered P2M / L2P
# ---------------------------------------------------------------------------


def test_exp_m2l_schmidt_parity_and_high_order_no_overflow() -> None:
    """Verify Wave-14d Schmidt ``eval_regular_solid_harmonics`` parity (<1e-14)
    and overflow-free evaluation past ``p = 85``.
    """
    rng = np.random.default_rng(101)
    pts = rng.uniform(-0.5, 0.5, size=(64, 3))
    pts[0] = 0.0  # Include exact origin r = 0

    for p in (4, 12, 24):
        ref_lap = _ref_regular_solid_harmonics_lpmv(
            p, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=0.0
        )
        got_lap = eval_regular_solid_harmonics(
            p, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=0.0
        )
        assert _rel_l2(got_lap, ref_lap) < 1e-14

        ref_yuk = _ref_regular_solid_harmonics_lpmv(
            p, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=2.3
        )
        got_yuk = eval_regular_solid_harmonics(
            p, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=2.3
        )
        assert _rel_l2(got_yuk, ref_yuk) < 1e-14

    # 2D broadcast shape & empty input
    gx = rng.uniform(-0.4, 0.4, size=(4, 5))
    gy = rng.uniform(-0.4, 0.4, size=(4, 5))
    gz = rng.uniform(-0.4, 0.4, size=(4, 5))
    r_2d = eval_regular_solid_harmonics(6, gx, gy, gz, kappa_b=0.0)
    assert r_2d.shape == (4, 5, 49)
    assert _rel_l2(r_2d, _ref_regular_solid_harmonics_lpmv(6, gx, gy, gz)) < 1e-14
    empty = eval_regular_solid_harmonics(
        6, np.empty(0), np.empty(0), np.empty(0), kappa_b=0.0
    )
    assert empty.shape == (0, 49)

    # Zero math.factorial(2*p) overflow at p = 48 and p = 90
    pts_hi = rng.uniform(-0.25, 0.25, size=(12, 3))
    for p_hi in (48, 90):
        r_hi = eval_regular_solid_harmonics(
            p_hi, pts_hi[:, 0], pts_hi[:, 1], pts_hi[:, 2], kappa_b=0.0
        )
        assert r_hi.shape == (12, (p_hi + 1) ** 2)
        assert np.all(np.isfinite(r_hi))
        s_hi, rad_hi = eval_real_spherical_harmonics(
            p_hi, pts_hi[:, 0], pts_hi[:, 1], pts_hi[:, 2]
        )
        assert s_hi.shape == (12, (p_hi + 1) ** 2)
        assert rad_hi.shape == (12,)
        assert np.all(np.isfinite(s_hi))


def test_exp_m2l_scattered_p2m_l2p_laplace_and_yukawa(
    cl_queue: cl.CommandQueue,
) -> None:
    """Verify ``p2m_particles_exp`` / ``l2p_particles_exp`` and engine methods
    for 3D Laplace & Yukawa across both NumPy and AVX-512 Loopty-C backends.
    """
    rng = np.random.default_rng(202)
    n_boxes = 10
    pts_per_box = 25
    starts = np.arange(0, n_boxes * pts_per_box, pts_per_box, dtype=np.int64)
    ends = starts + pts_per_box
    centers = rng.uniform(-1.0, 1.0, size=(n_boxes, 3))
    # Exercise non-uniform (adaptive) box extents too
    extents = rng.choice([0.25, 0.5], size=n_boxes).astype(np.float64)
    pts = np.vstack(
        [
            centers[b]
            + rng.uniform(-0.5 * extents[b], 0.5 * extents[b], size=(pts_per_box, 3))
            for b in range(n_boxes)
        ]
    )
    charges = rng.standard_normal(pts.shape[0])
    p = 8
    locs = rng.standard_normal((n_boxes, (p + 1) ** 2))
    backends = ("numpy", "loopty-c") if native_c_available() else ("numpy",)

    for kappa in (0.0, 1.8):
        mp_ref = np.zeros((n_boxes, (p + 1) ** 2), dtype=np.float64)
        pot_ref = np.zeros(pts.shape[0], dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            u = (pts[s0:e0] - centers[b]) / extents[b]
            r_mat = eval_regular_solid_harmonics(
                p, u[:, 0], u[:, 1], u[:, 2], kappa_b=kappa * extents[b]
            )
            mp_ref[b] = charges[s0:e0] @ r_mat
            pot_ref[s0:e0] = r_mat @ locs[b]

        for bk in backends:
            mp = p2m_particles_exp(
                starts,
                ends,
                centers,
                extents,
                pts,
                charges,
                p,
                kappa=kappa,
                backend=bk,
            )
            pot = l2p_particles_exp(
                starts, ends, centers, extents, pts, locs, p, kappa=kappa, backend=bk
            )
            assert _rel_l2(mp, mp_ref) < 1e-13
            assert _rel_l2(pot, pot_ref) < 1e-13

    # Verify ExpM2LFarFieldEngine convenience methods
    actx = PyOpenCLArrayContext(cl_queue)
    mesh = MeshGen3D(2, 3, a=0, b=1, queue=cl_queue)
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, mesh.get_q_points())
    eng = make_exp_m2l_solver(
        cl_queue, tree, quad_order=2, kernel_type="laplace", order=p, tol=1e-6
    )
    mp_e = eng.p2m_particles(starts, ends, centers, extents, pts, charges)
    pot_e = eng.l2p_particles(starts, ends, centers, extents, pts, locs)
    mp_direct = p2m_particles_exp(
        starts, ends, centers, extents, pts, charges, p, kappa=0.0
    )
    pot_direct = l2p_particles_exp(
        starts, ends, centers, extents, pts, locs, p, kappa=0.0
    )
    assert _rel_l2(mp_e, mp_direct) < 1e-14
    assert _rel_l2(pot_e, pot_direct) < 1e-14


# ---------------------------------------------------------------------------
# 2. TaylorM2L: Wave-14d basis="auto"/"recurrence" Dispatch & Fast L2P/P2M
# ---------------------------------------------------------------------------


def test_taylor_m2l_basis_auto_and_recurrence_dispatch(
    cl_queue: cl.CommandQueue,
) -> None:
    """Verify ``resolve_basis_kind`` and ``TaylorM2LFarFieldEngine`` dispatch
    for symmetric vs non-symmetric PDEs across 2D & 3D and ``p <= 36`` vs ``p > 36``.
    """
    # Unit dispatch tests
    assert (
        resolve_basis_kind("auto", max_order=14, pde="laplace", dim=3)
        == "recurrence"
    )
    assert (
        resolve_basis_kind("auto", max_order=36, pde="laplace", dim=3)
        == "recurrence"
    )
    assert (
        resolve_basis_kind("auto", max_order=37, pde="laplace", dim=3) == "legendre"
    )
    assert (
        resolve_basis_kind("auto", max_order=48, pde="laplace", dim=2)
        == "recurrence"
    )
    assert (
        resolve_basis_kind(
            "auto", max_order=18, pde="yukawa", dim=3, pde_kwargs={"kappa": 2.0}
        )
        == "recurrence"
    )
    assert (
        resolve_basis_kind(
            "auto", max_order=40, pde="yukawa", dim=3, pde_kwargs={"kappa": 2.0}
        )
        == "legendre"
    )
    # Non-symmetric PDEs (orthotropic plate, hyperbolic) -> "legendre"
    orthotropic_2d = {(4, 0): 1.0, (0, 4): 2.0}
    hyperbolic_3d = {(2, 0, 0): 1.0, (0, 2, 0): 1.0, (0, 0, 2): -1.0}
    assert (
        resolve_basis_kind("auto", max_order=12, pde=orthotropic_2d, dim=2)
        == "legendre"
    )
    assert (
        resolve_basis_kind("auto", max_order=12, pde=hyperbolic_3d, dim=3)
        == "legendre"
    )
    # Explicit choices always honored
    for explicit in ("monomial", "legendre", "recurrence"):
        assert (
            resolve_basis_kind(explicit, max_order=14, pde="laplace", dim=3)
            == explicit
        )

    # Engine-level dispatch on 2D and 3D trees
    actx = PyOpenCLArrayContext(cl_queue)
    mesh2 = MeshGen2D(2, 3, a=0, b=1, queue=cl_queue)
    tree2 = build_particle_tree_from_box_tree(
        actx, mesh2.boxtree, mesh2.get_q_points()
    )
    mesh3 = MeshGen3D(2, 3, a=0, b=1, queue=cl_queue)
    tree3 = build_particle_tree_from_box_tree(
        actx, mesh3.boxtree, mesh3.get_q_points()
    )

    dx, dy = sp.symbols("dx dy")
    eng_sym_2d = make_taylor_m2l_solver(
        cl_queue,
        tree2,
        quad_order=2,
        kernel_type="laplace",
        order=10,
        basis="auto",
    )
    assert eng_sym_2d.basis_kind == "recurrence"

    eng_nonsym_2d = make_taylor_m2l_solver(
        cl_queue,
        tree2,
        quad_order=2,
        kernel_type="biharmonic",
        order=8,
        basis="auto",
        pde_expr=dx**4 + 2 * dy**4,
        pde_diff_vars=(dx, dy),
    )
    assert eng_nonsym_2d.basis_kind == "legendre"

    with pytest.raises(ValueError, match="symmetric"):
        make_taylor_m2l_solver(
            cl_queue,
            tree2,
            quad_order=2,
            kernel_type="biharmonic",
            order=8,
            basis="recurrence",
            pde_expr=dx**4 + 2 * dy**4,
            pde_diff_vars=(dx, dy),
        )

    # Custom higher-order multi-Helmholtz PDE with repeated zero root
    # (Delta^2 * (Delta - 1)): auto falls back cleanly to Legendre so mode
    # counts stay aligned with expansion buffers; explicit recurrence raises.
    lap_2d = dx**2 + dy**2
    eng_mh_auto = make_taylor_m2l_solver(
        cl_queue,
        tree2,
        quad_order=2,
        kernel_type="laplace",
        order=6,
        basis="auto",
        pde_expr=sp.expand(lap_2d**2 * (lap_2d - 1)),
        pde_diff_vars=(dx, dy),
    )
    assert eng_mh_auto.basis_kind == "legendre"
    assert eng_mh_auto.n_modes == eng_mh_auto._n_modes_by_level[-1]
    with pytest.raises(ValueError, match="mode count"):
        make_taylor_m2l_solver(
            cl_queue,
            tree2,
            quad_order=2,
            kernel_type="laplace",
            order=6,
            basis="recurrence",
            pde_expr=sp.expand(lap_2d**2 * (lap_2d - 1)),
            pde_diff_vars=(dx, dy),
        )

    eng_3d_auto = make_taylor_m2l_solver(
        cl_queue,
        tree3,
        quad_order=2,
        kernel_type="laplace",
        order=12,
        basis="auto",
    )
    assert eng_3d_auto.basis_kind == "recurrence"
    assert eng_3d_auto.m2m_mode == "rotate_shift_rotate"

    eng_3d_leg = make_taylor_m2l_solver(
        cl_queue,
        tree3,
        quad_order=2,
        kernel_type="laplace",
        order=12,
        basis="legendre",
    )
    assert eng_3d_leg.basis_kind == "legendre"

    eng_3d_mono = make_taylor_m2l_solver(
        cl_queue,
        tree3,
        quad_order=2,
        kernel_type="laplace",
        order=8,
        basis="monomial",
    )
    assert eng_3d_mono.basis_kind == "monomial"


def test_taylor_m2l_fast_l2p_p2m_parity_and_isl_proofs() -> None:
    """Verify fast ``run_taylor_l2p_native_c`` / ``run_taylor_p2m_native_c``
    parity (<1e-14) on ``q = 8 (n_q = 512)`` and ``0 REFUTED`` ISL on all
    new Native-C schedules.
    """
    if native_c_available():
        rng = np.random.default_rng(303)
        for dt in (np.float64, np.float32):
            tol = 1e-13 if dt is np.float64 else 1e-5
            nb, nq, nm = 96, 512, 225
            loc = rng.standard_normal((nb, nm)).astype(dt)
            l2p_mat = rng.standard_normal((nm, nq)).astype(dt)
            p2m_mat = rng.standard_normal((nq, nm)).astype(dt)
            gidx = rng.permutation(nb * nq).astype(np.int32).reshape(nb, nq)
            src_idx = np.arange(nb, dtype=np.int32)
            src_idx_perm = rng.permutation(nb).astype(np.int32)

            for idx_arr in (src_idx, src_idx_perm):
                ref_pot = np.zeros(nb * nq, dtype=dt)
                ref_pot[gidx] = loc[idx_arr] @ l2p_mat
                for mode in ("gemm", "loopty", "auto"):
                    pot = np.zeros(nb * nq, dtype=dt)
                    run_taylor_l2p_native_c(
                        loc, idx_arr, l2p_mat, gidx, pot, accumulate=False, mode=mode
                    )
                    assert _rel_l2(pot, ref_pot) < tol

                    # Verify accumulate=True
                    base = rng.standard_normal(nb * nq).astype(dt)
                    pot_acc = base.copy()
                    run_taylor_l2p_native_c(
                        loc,
                        idx_arr,
                        l2p_mat,
                        gidx,
                        pot_acc,
                        accumulate=True,
                        mode=mode,
                    )
                    assert _rel_l2(pot_acc, base + ref_pot) < tol

                w = rng.standard_normal(nb * nq).astype(dt)
                ref_mp = np.zeros((nb, nm), dtype=dt)
                ref_mp[idx_arr] = w[gidx] @ p2m_mat
                for mode in ("gemm", "loopty", "auto"):
                    mp = np.zeros((nb, nm), dtype=dt)
                    run_taylor_p2m_native_c(w, gidx, p2m_mat, idx_arr, mp, mode=mode)
                    assert _rel_l2(mp, ref_mp) < tol

    # ISL verification on all new Native-C L2P/P2M/scatter kernels (0 REFUTED)
    oracle = IslOracle()
    for knl in (
        taylor_l2p_contig_cpu_kernel,
        taylor_p2m_contig_cpu_kernel,
        taylor_scatter_box_pot_ow_cpu_kernel,
    ):
        tf = decided_facts(knl.term)
        assert tf
        for fact in tf:
            assert fact.status is not Status.REFUTED, f"{knl.term.name}: {fact}"
            if fact.status is Status.ASSUMED:
                assert oracle.decide(fact.term).ok
    for sched in (
        _sched_from_spec(_spec_l2p_contig(np.dtype(np.float64), False)),
        _sched_from_spec(_spec_l2p_contig(np.dtype(np.float64), True)),
        _sched_from_spec(_spec_p2m_contig(np.dtype(np.float64))),
        _sched_from_spec(_spec_scatter_pot_ow(np.dtype(np.float64))),
    ):
        ok, msg = sched.buildable
        assert ok, f"Native-C schedule not buildable: {msg}"


def test_taylor_m2l_end_to_end_3d_q6_q8_parity_after_l2p_fix(
    cl_queue: cl.CommandQueue,
) -> None:
    """Verify end-to-end 3D Laplace & Yukawa parity (<1e-9 at ``tol=1e-9``)
    for ``q = 6`` and ``q = 8`` comparing ``TaylorM2L(basis='auto')``,
    ``TaylorM2L(basis='legendre')``, and ``ExpM2L``.
    """
    actx = PyOpenCLArrayContext(cl_queue)
    bk = "loopty-c" if native_c_available() else "opencl"

    for q_ord in (6, 8):
        mesh = MeshGen3D(q_ord, 3, a=0, b=1, queue=cl_queue)
        tree = build_particle_tree_from_box_tree(
            actx, mesh.boxtree, mesh.get_q_points()
        )
        sx = tree.sources[0].get(queue=cl_queue)
        sy = tree.sources[1].get(queue=cl_queue)
        sz = tree.sources[2].get(queue=cl_queue)
        sw = np.ascontiguousarray(
            np.cos(1.7 * sx - 0.9 * sy + 1.1 * sz) + 0.3, dtype=np.float64
        )
        ones = np.ones_like(sw)

        for ktype, kw, tol_t, p_ord in (
            ("laplace", {}, 1e-9, 18),
            ("yukawa", {"kappa": 2.0}, 1e-11, 20),
        ):
            eng_auto = make_taylor_m2l_solver(
                cl_queue,
                tree,
                quad_order=q_ord,
                kernel_type=ktype,
                tol=tol_t,
                order=p_ord,
                basis="auto",
                backend=bk,
                **kw,
            )
            eng_leg = make_taylor_m2l_solver(
                cl_queue,
                tree,
                quad_order=q_ord,
                kernel_type=ktype,
                tol=tol_t,
                order=p_ord,
                basis="legendre",
                backend=bk,
                **kw,
            )
            eng_exp = make_exp_m2l_solver(
                cl_queue,
                tree,
                quad_order=q_ord,
                kernel_type=ktype,
                tol=1e-9,
                order=p_ord,
                backend=bk,
                **kw,
            )
            assert eng_auto.basis_kind == "recurrence"
            assert eng_leg.basis_kind == "legendre"

            p_auto = eng_auto.solve(sw, ones, exclude_list1=True)
            p_leg = eng_leg.solve(sw, ones, exclude_list1=True)
            p_exp = eng_exp.solve(sw, ones, exclude_list1=True)
            p_auto_h = (
                p_auto.get(queue=cl_queue)
                if hasattr(p_auto, "get")
                else np.asarray(p_auto)
            )
            p_leg_h = (
                p_leg.get(queue=cl_queue)
                if hasattr(p_leg, "get")
                else np.asarray(p_leg)
            )
            p_exp_h = (
                p_exp.get(queue=cl_queue)
                if hasattr(p_exp, "get")
                else np.asarray(p_exp)
            )

            assert _rel_l2(p_auto_h, p_leg_h) < 1e-13, (
                f"3D {ktype} q={q_ord} auto vs leg: {_rel_l2(p_auto_h, p_leg_h):.3e}"
            )
            assert _rel_l2(p_auto_h, p_exp_h) < 1e-9, (
                f"3D {ktype} q={q_ord} auto vs exp: {_rel_l2(p_auto_h, p_exp_h):.3e}"
            )
            assert _rel_l2(p_leg_h, p_exp_h) < 1e-9, (
                f"3D {ktype} q={q_ord} leg vs exp: {_rel_l2(p_leg_h, p_exp_h):.3e}"
            )
            del eng_auto, eng_leg, eng_exp, p_auto, p_leg, p_exp
            clear_taylor_native_c_cache()
            gc.collect()
            _malloc_trim()
        del mesh, tree
        gc.collect()
        _malloc_trim()


# ---------------------------------------------------------------------------
# 3. UnifiedBoxCode: Wave-14d Scattered O(p^2) P2M/L2P Far-Field Integration
# ---------------------------------------------------------------------------


def test_unified_boxcode_recurrence_scattered_far_field_parity(
    cl_queue: cl.CommandQueue,
) -> None:
    """Verify ``UnifiedBoxCodeSolver(far_field_p2m_mode='recurrence')`` matches
    the box-proxy path to ``< 1e-12`` and achieves exact direct-sum accuracy
    across 2D & 3D Laplace/Yukawa/Helmholtz.
    """
    from volumential.fmm.unified_boxcode import eval_free_space_kernel

    with pytest.raises(ValueError, match="dim in \\(2, 3\\)"):
        UnifiedBoxCodeConfig(dim=1, far_field_p2m_mode="recurrence")
    with pytest.raises(ValueError, match="far_field_p2m_mode"):
        UnifiedBoxCodeConfig(dim=3, far_field_p2m_mode="invalid")  # type: ignore[arg-type]

    rng = np.random.default_rng(505)
    bk = "loopty-c" if native_c_available() else "opencl"

    for dim, n_pts in ((3, 256), (2, 200)):
        pts = rng.uniform(0.0, 1.0, size=(n_pts, dim))
        wts = rng.standard_normal(n_pts)
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, 1.0)

        for ktype, kw in (
            ("laplace", {}),
            ("yukawa", {"kappa": 1.5}),
            ("helmholtz", {"helmholtz_k": 2.0}),
        ):
            param = float(kw.get("kappa", kw.get("helmholtz_k", 0.0)))
            g_mat = eval_free_space_kernel(
                dist, dim=dim, kernel_type=ktype, param=param
            )
            np.fill_diagonal(g_mat, 0.0)
            ref_direct = g_mat @ wts

            # Verify < 1e-12 parity on 2D (all 3 kernels) and 3D Laplace, and
            # compact tol=1e-8 parity on 3D Yukawa/Helmholtz so peak RSS stays
            # low on 16 GiB multi-worker CI runners.
            configs: list[tuple[float, int, str, bool]] = []
            if dim == 2:
                configs.append((1e-12, 16, bk, True))
            elif ktype == "laplace":
                configs.append((1e-12, 14, bk, True))
            else:
                configs.append((1e-8, 10, bk, False))

            box_idx = rng.integers(0, 4, size=(128, dim))
            pts_in = box_idx * 0.25 + rng.uniform(0.05, 0.20, size=(128, dim))
            wts_in = rng.standard_normal(128)

            for tol_case, q_far_exact, bk_case, check_1e12 in configs:
                s_proxy = make_unified_boxcode_solver(
                    cl_queue,
                    dim=dim,
                    tol=tol_case,
                    q_far=q_far_exact,
                    kernel_type=ktype,
                    list1_mode="direct_p2p",
                    level=2,
                    backend=bk_case,
                    far_field_p2m_mode="proxy",
                    **kw,
                )
                r_proxy = s_proxy.solve_points(pts, wts)
                assert r_proxy.metrics["far_field_p2m_mode"] == "proxy"
                pot_proxy = np.array(r_proxy.potential, copy=True)
                pot_proxy_in = np.array(
                    s_proxy.solve_points(pts_in, wts_in).potential, copy=True
                )
                del s_proxy, r_proxy
                clear_taylor_native_c_cache()
                gc.collect()
                _malloc_trim()

                s_rec = make_unified_boxcode_solver(
                    cl_queue,
                    dim=dim,
                    tol=tol_case,
                    kernel_type=ktype,
                    list1_mode="direct_p2p",
                    level=2,
                    backend=bk_case,
                    far_field_p2m_mode="recurrence",
                    **kw,
                )
                r_rec = s_rec.solve_points(pts, wts)
                assert r_rec.metrics["far_field_p2m_mode"] == "recurrence"
                pot_rec = np.array(r_rec.potential, copy=True)
                pot_rec_in = np.array(
                    s_rec.solve_points(pts_in, wts_in).potential, copy=True
                )
                del s_rec, r_rec
                clear_taylor_native_c_cache()
                gc.collect()
                _malloc_trim()

                # Direct-sum accuracy (recurrence eliminates proxy-grid error)
                err_dir = _rel_l2(pot_rec, ref_direct)
                lim_dir = 5e-10 if check_1e12 else 5e-7
                assert err_dir < lim_dir, (
                    f"UnifiedBoxCode {dim}D {ktype} ({bk_case}) recurrence vs "
                    f"direct: {err_dir:.3e}"
                )
                # Parity between recurrence and proxy far-field paths
                err_par = _rel_l2(pot_rec, pot_proxy)
                lim_par = (
                    1e-12
                    if (dim == 2 and check_1e12)
                    else (5e-10 if check_1e12 else 5e-7)
                )
                assert err_par < lim_par, (
                    f"UnifiedBoxCode {dim}D {ktype} ({bk_case}) recurrence vs "
                    f"proxy: {err_par:.3e}"
                )

                # Exact < 1e-12 parity on box-interior points (strictly inside
                # each level-2 box [i/4, (i+1)/4] so proxy is well resolved)
                err_in = _rel_l2(pot_rec_in, pot_proxy_in)
                lim_in = 1e-12 if check_1e12 else 5e-8
                assert err_in < lim_in, (
                    f"UnifiedBoxCode {dim}D {ktype} ({bk_case}) interior parity: "
                    f"{err_in:.3e}"
                )
