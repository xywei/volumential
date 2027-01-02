# SPDX-License-Identifier: MIT
"""Tests of the symmetric route for List 3 and List 4."""

from __future__ import annotations

import gc
import math
from functools import lru_cache
from typing import Any

import numpy as np
import pytest
import sympy as sp
from lanky.ledger import Status
from loopty import Schedule

import pyopencl as cl
import sumpy.kernel as sk
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.host import aligned_empty, aligned_zeros
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._unequal_lists_exec import (
    NativeCRunner,
    OpenCLRunner,
    native_c_panel_width,
    opencl_panel_width,
)
from volumential.fmm._unequal_lists_kernels import unequal_schedule
from volumential.fmm.exp_m2l import (
    ExpM2LConfig,
    eval_singular_solid_harmonics,
    make_exp_m2l_solver,
)
from volumential.fmm.native_driver import build_native_fmm_plan, to_host
from volumential.fmm.taylor_m2l import (
    TaylorM2LConfig,
    build_1d_dyadic_plan,
    make_taylor_m2l_solver,
)
from volumential.fmm.unequal_lists import (
    LevelModes,
    build_unequal_list_plan,
    find_box_symmetries,
    resolve_unequal_lists_route,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D
from volumential.mesh.tree import (
    QuadratureOnBoxTree,
    adapt_boxtree,
    build_particle_tree_from_box_tree,
)


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip

needs_c = pytest.mark.skipif(
    not native_c_available(), reason="No working C99 compiler"
)
BACKENDS = [pytest.param("loopty-c", marks=needs_c), "opencl"]
ROUNDING = {"fp64": 1.0e-12, "fp32": 1.0e-5, "fp16_mixed": 1.0e-5}


@lru_cache(maxsize=1)
def _queue() -> cl.CommandQueue:
    return cl.CommandQueue(create_fp64_context_or_skip())


@pytest.fixture(scope="module", autouse=True)
def _teardown():
    yield
    _problem.cache_clear()
    _queue.cache_clear()
    gc.collect()


def _rel(actual: Any, ref: Any) -> float:
    return float(np.linalg.norm(actual - ref) / np.linalg.norm(ref))


def _marker(name: str, dim: int):
    rng, corner = np.random.default_rng(7), np.full(dim, 0.3)

    def mark(tree: Any) -> np.ndarray:
        x = np.asarray(tree.leaf_centers)
        x, lev = (x if x.shape[1] == dim else x.T), np.asarray(tree.leaf_levels)
        if name == "one":
            return (lev == 2) & np.all(x < 0.5, axis=1)
        if name == "graded":
            return np.max(np.abs(x - corner), axis=1) <= 0.5 ** (lev + 1)
        return rng.random(lev.size) < (0.12 if lev.size < 200 else 0.0)

    return mark


@lru_cache(maxsize=4)
def _problem(name: str, dim: int, q: int) -> tuple[Any, np.ndarray, np.ndarray]:
    queue = _queue()
    mesh = (MeshGen2D if dim == 2 else MeshGen3D)(q, 3, a=0.0, b=1.0, queue=queue)
    tree, _ = adapt_boxtree(
        mesh.boxtree, _marker(name, dim),
        max_level=4 if dim == 3 else 6, max_passes=4,
    )
    mesh.boxtree = tree
    mesh.quadrature = QuadratureOnBoxTree(tree, mesh.quadrature_formula)
    pts = np.asarray(mesh.get_q_points())
    pts = pts if pts.shape[1] == dim else pts.T
    ptree = build_particle_tree_from_box_tree(PyOpenCLArrayContext(queue), tree, pts)
    plan = build_native_fmm_plan(
        ptree, traversal_mode="implicit_morton", queue=queue
    )
    f = np.sin(5.0 * pts[:, 0] + 1.0) * np.cos(3.0 * pts[:, 1]) + 0.3
    return plan, np.asarray(mesh.get_q_weights()), f


def _gaussian_problem(queue: Any, q: int, rate: float = 80.0):
    """Return ``(plan, w, f, exact)`` for a 3D Gaussian on the 'one' tree."""
    plan, w, _ = _problem("one", 3, q)
    tree = plan.traversal.tree
    ids = np.asarray(to_host(queue, tree.user_source_ids))
    pts = np.empty((ids.size, 3))
    pts[ids] = np.stack([to_host(queue, x) for x in tree.sources], axis=1)
    r = np.linalg.norm(pts - 0.45, axis=1)
    f = np.exp(-rate * r**2)
    erf = np.array([math.erf(math.sqrt(rate) * x) for x in r])
    exact = (math.pi / rate) ** 1.5 * erf / (4.0 * math.pi * r)
    return plan, w, f, exact


def _far_field(engine: Any, w: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.asarray(to_host(_queue(), engine.solve(w * f, f, exclude_list1=True)))


def _compare_routes(make: Any, w: np.ndarray, f: np.ndarray, tol: float) -> Any:
    stored, symmetric = make("stored"), make("symmetric")
    ref = _far_field(stored, w, f)
    assert _rel(_far_field(symmetric, w, f), ref) < tol
    assert _rel(_far_field(symmetric, w, f), ref) < tol
    old, new = stored.unequal_lists_report(), symmetric.unequal_lists_report()
    assert (old.route, new.route) == ("stored", "symmetric")
    assert old.n_pairs == new.n_pairs and min(new.n_pairs) > 0
    assert min(new.matrix_bytes, new.index_bytes, new.work_bytes) > 0
    del stored, symmetric
    gc.collect()
    return new


def _harmonics(order: int, kappa: float = 0.0):
    return lambda x: eval_singular_solid_harmonics(
        order, x[:, 0], x[:, 1], x[:, 2], kappa_b=kappa
    )


def _positions_2to1(dim: int) -> np.ndarray:
    grid = np.meshgrid(*([np.arange(-2.5, 3.0)] * dim), indexing="ij")
    pos = np.stack([g.ravel() for g in grid], axis=1)
    return pos[np.max(np.abs(pos), axis=1) > 2.0]


def _model_boxes(dim: int):
    small = np.floor(_positions_2to1(dim) + 5.0).astype(np.int64)
    coords = np.concatenate([np.full((1, dim), 2, dtype=np.int64), small])
    return coords, np.r_[3, np.full(len(small), 4)]


def _model_plan(kind, dim, q, modes_of, dtype, width, *, pick=None, **kw):
    coords, levels = _model_boxes(dim)
    small = np.arange(1, len(coords))
    small = small if pick is None else small[pick]
    node = np.random.default_rng(1).permutation(q**dim)[None, :]
    plan = build_unequal_list_plan(
        kind, small=small, large=np.zeros(small.size, np.int64), coords=coords,
        levels=levels, level_starts=np.array([0, 0, 0, 0, 1, len(coords)]),
        quad_order=q, level_modes=modes_of, node_index=lambda boxes: node[boxes],
        dtype=dtype, width=width, **kw,
    )
    return plan, small, coords, node[0]


def _direct(kind, small, coords, node, q, modes, scale, data):
    dim, x = coords.shape[1], np.polynomial.legendre.leggauss(q)[0]
    unit = np.stack([g.ravel() for g in np.meshgrid(*([x] * dim), indexing="ij")], 1)
    pts = 2.0 * coords[0] + 1.0 + unit
    dt = np.result_type(data.dtype, np.float64)
    n_small, n_modes = len(coords) - 1, modes(unit[:1] + 9.0).shape[1]
    out = np.zeros(q**dim if kind == 3 else (n_small, n_modes), dtype=dt)
    for b in small:
        mat = scale * modes(pts - (coords[b] + 0.5))
        if kind == 3:
            out[node] += mat @ data[b - 1]
        else:
            out[b - 1] += mat.T @ data[node]
    return out


@pytest.mark.parametrize("dim", [2, 3])
def test_positions_and_classes(dim):
    n_pos = {2: 20, 3: 152}[dim]
    assert len(_positions_2to1(dim)) == n_pos
    radial = lambda x: np.stack(  # noqa: E731
        [1.0 / (r := np.linalg.norm(x, axis=1)), r], axis=1
    )
    plan, *_ = _model_plan(
        3, dim, 3, lambda lev: LevelModes(0, 1.0, 2, radial), np.float64, 8
    )
    assert plan.n_matrices == {2: 3, 3: 6}[dim] and plan.n_pairs == n_pos
    if dim == 3:
        plan, *_ = _model_plan(
            3, 3, 3, lambda lev: LevelModes(0, 1.0, 16, _harmonics(3)), np.float64, 8
        )
        assert plan.n_matrices == 12


@pytest.mark.parametrize(("q", "order"), [(3, 4), (4, 9)])
def test_symmetries_of_solid_harmonics(q, order):
    modes = _harmonics(order, 0.7)
    sym = find_box_symmetries(modes, 3, q)
    assert len(sym) == 16
    x = np.polynomial.legendre.leggauss(q)[0]
    t = np.stack([g.ravel() for g in np.meshgrid(x, x, x, indexing="ij")], axis=1)
    y = np.random.default_rng(3).uniform(1.0, 2.0, (5, 3))
    for g in range(len(sym)):
        np.testing.assert_allclose(
            sym.signs[g] * t[:, sym.axes[g]], t[sym.node[g]], atol=1e-15
        )
        np.testing.assert_allclose(
            modes(sym.signs[g] * y[:, sym.axes[g]]),
            sym.sign[g] * modes(y)[:, sym.mode[g]], rtol=1e-12, atol=1e-12,
        )


def test_missing_symmetry_costs_memory_only():
    def lopsided(x):
        r = np.linalg.norm(x - np.array([0.1, 0.03, -0.07]), axis=1)
        return np.stack([1.0 / r, x[:, 0] / r + 0.2 / r], axis=1)

    assert len(find_box_symmetries(lopsided, 3, 3)) == 1
    plan, *_ = _model_plan(
        4, 3, 3, lambda lev: LevelModes(0, 1.0, 2, lopsided), np.float64, 8
    )
    assert plan.n_matrices == 152


def _run_model(plan, kind, dtype, small, coords, node, q, modes, runner, n_modes):
    rng = np.random.default_rng(11)
    dim, n_small = coords.shape[1], len(coords) - 1
    parts = 2 if plan.is_complex else 1
    data = rng.standard_normal(
        (parts, *((n_small, n_modes) if kind == 3 else (q**dim,)))
    ).astype(dtype)
    osh = (q**dim,) if kind == 3 else (n_small, n_modes)
    outs = [np.zeros(osh, dtype) for _ in range(parts)]
    if isinstance(runner, OpenCLRunner):
        import pyopencl.array as cla
        move = lambda a: cla.to_device(_queue(), a)  # noqa: E731
    else:
        move = np.asarray
    data_b, out_b = [move(d) for d in data], [move(o) for o in outs]
    mode_b, node_b = (data_b, out_b) if kind == 3 else (out_b, data_b)
    levels = [[m] * 5 for m in mode_b]
    if isinstance(runner, OpenCLRunner):
        runner.run(_queue(), levels, node_b).wait()
    else:
        runner.apply(levels, node_b)
    got = [np.asarray(to_host(_queue(), o), np.float64) for o in out_b]
    dat = data.astype(np.float64)
    got_v, dat_v = (
        (got[0] + 1j * got[1], dat[0] + 1j * dat[1])
        if plan.is_complex else (got[0], dat[0])
    )
    return got_v, _direct(kind, small, coords, node, q, modes, 0.3, dat_v)


@pytest.mark.parametrize(("backend", "dtype", "kind", "is_complex"), [
    pytest.param("loopty-c", np.float64, 3, False, marks=needs_c),
    pytest.param("loopty-c", np.float64, 4, True, marks=needs_c),
    pytest.param("loopty-c", np.float32, 3, True, marks=needs_c),
    pytest.param("loopty-c", np.float32, 4, False, marks=needs_c),
    ("opencl", np.float64, 3, True), ("opencl", np.float32, 4, False),
    ("opencl-groups", np.float64, 4, False), ("opencl-groups", np.float32, 3, True),
])
def test_plan_against_every_pair(backend, dtype, kind, is_complex):
    base, q = _harmonics(5), 4
    modes = (
        (lambda x: base(x) * (1.0 + 0.3j * np.linalg.norm(x, axis=1)[:, None]))
        if is_complex else base
    )
    width = (
        native_c_panel_width(dtype)
        if backend == "loopty-c" else opencl_panel_width()
    )
    plan, small, coords, node = _model_plan(
        kind, 3, q, lambda lev: LevelModes(0, 0.3, 36, modes), dtype, width,
        is_complex=is_complex,
    )
    if backend == "loopty-c":
        runner: Any = NativeCRunner(plan)
    else:
        runner = OpenCLRunner(plan, _queue())
        if backend == "opencl-groups":
            if _queue().device.max_work_group_size < 128:
                pytest.skip("device has small work groups")
            runner._wg = 32
    got, ref = _run_model(
        plan, kind, dtype, small, coords, node, q, modes, runner, 36
    )
    assert _rel(got, ref) < (1e-13 if dtype == np.float64 else 2e-6)


@needs_c
@pytest.mark.parametrize(("q", "kind", "dtype"), [
    (3, 3, np.float64), (3, 4, np.float64), (4, 3, np.float64), (7, 4, np.float64),
    (8, 3, np.float64), (12, 4, np.float64), (15, 3, np.float64),
    (16, 4, np.float64), (20, 3, np.float64), (20, 4, np.float64),
    (3, 3, np.float32), (8, 4, np.float32), (15, 3, np.float32), (20, 4, np.float32),
])
def test_all_quadrature_orders(q, kind, dtype):
    order = min(q - 1, 15)
    modes, n_modes = _harmonics(order), (order + 1) ** 2
    pick = np.sort(np.random.default_rng(q).choice(152, 12, replace=False))
    plan, small, coords, node = _model_plan(
        kind, 3, q, lambda lev: LevelModes(0, 0.3, n_modes, modes),
        dtype, native_c_panel_width(dtype), pick=pick,
    )
    got, ref = _run_model(
        plan, kind, dtype, small, coords, node, q, modes,
        NativeCRunner(plan), n_modes,
    )
    assert _rel(got, ref) < (1e-12 if dtype == np.float64 else 5e-6)


@pytest.mark.parametrize(("backend", "tree", "precision", "kappa"), [
    pytest.param("loopty-c", "one", "fp64", 0.0, marks=needs_c),
    pytest.param("loopty-c", "random", "fp32", 0.0, marks=needs_c),
    pytest.param("loopty-c", "random", "fp16_mixed", 0.0, marks=needs_c),
    pytest.param("loopty-c", "one", "fp64", 2.0, marks=needs_c),
    pytest.param("loopty-c", "random", "fp32", 2.0, marks=needs_c),
    ("opencl", "one", "fp64", 0.0), ("opencl", "graded", "fp64", 2.0),
    ("opencl", "random", "fp16_mixed", 2.0),
])
def test_exp_engine_routes_agree(backend, tree, precision, kappa):
    plan, w, f = _problem(tree, 3, 3)
    kern = sk.YukawaKernel(3) if kappa else sk.LaplaceKernel(3)
    rep = _compare_routes(
        lambda route: make_exp_m2l_solver(
            _queue(), plan, quad_order=3, kernel=kern,
            kernel_extra_kwargs={"lam": kappa} if kappa else None,
            tol=1e-6 if precision == "fp64" else 1e-4, precision=precision,
            backend=backend, unequal_lists=route,
        ),
        w, f, ROUNDING[precision],
    )
    if not kappa:
        assert max(rep.n_matrices) == 12
    gc.collect()


@pytest.mark.parametrize(("backend", "upsampling"), [
    pytest.param("loopty-c", 1.0, marks=needs_c),
    pytest.param("loopty-c", 1.5, marks=needs_c),
    ("opencl", 1.5),
])
def test_list4_upsampling_is_the_same(backend, upsampling):
    plan, w, f = _problem("one", 3, 3)
    _compare_routes(
        lambda route: make_exp_m2l_solver(
            _queue(), plan, quad_order=3, tol=1e-6, precision="fp64",
            list4_upsampling=upsampling, backend=backend, unequal_lists=route,
        ),
        w, f, 1e-12,
    )
    gc.collect()


TAYLOR_CASES = {
    "laplace3d": 4, "laplace3d-legendre": 4, "laplace3d-monomial": 16,
    "laplace3d-orders": 4, "yukawa3d": 4, "helmholtz3d": 16,
    "helmholtz3d-recurrence": 4, "biharmonic3d": 1, "laplace2d": 8,
    "yukawa2d": 8, "helmholtz2d": 4, "helmholtz2d-recurrence": 8,
    "biharmonic2d": 8, "stokeslet2d": 4,
}


def _taylor_case(name: str) -> tuple[int, dict[str, Any]]:
    k3, l3 = {"tol": 1e-6}, sk.LaplaceKernel(3)
    h = {"kernel_type": "helmholtz"}
    return {
        "laplace3d": (3, {"kernel": l3, **k3}),
        "laplace3d-legendre": (3, {"kernel": l3, "basis": "legendre", **k3}),
        "laplace3d-monomial": (3, {"kernel": l3, "basis": "monomial", **k3}),
        "laplace3d-orders": (3, {"kernel": l3, "order_by_level": "auto", **k3}),
        "yukawa3d": (3, {"kernel_type": "yukawa", "kappa": 2.0, **k3}),
        "helmholtz3d": (3, {**h, "helmholtz_k": 2.0, **k3}),
        "helmholtz3d-recurrence": (3, {**h, "helmholtz_k": 12.0, **k3}),
        "biharmonic3d": (3, {"kernel": sk.BiharmonicKernel(3), **k3}),
        "laplace2d": (2, {"kernel": sk.LaplaceKernel(2), **k3}),
        "yukawa2d": (2, {"kernel_type": "yukawa", "kappa": 2.0, **k3}),
        "helmholtz2d": (2, {**h, "helmholtz_k": 4.0, **k3}),
        "helmholtz2d-recurrence": (2, {**h, "helmholtz_k": 4.0, "tol": 1e-9}),
        "biharmonic2d": (2, {"kernel": sk.BiharmonicKernel(2), **k3}),
        "stokeslet2d": (2, {
            "kernel": sk.StokesletComponentKernel(2, 0, 1),
            "kernel_extra_kwargs": {"mu": 1.5}, **k3,
        }),
    }[name]


@pytest.mark.parametrize(("backend", "case"), [
    *(pytest.param("loopty-c", c, marks=needs_c) for c in TAYLOR_CASES),
    ("opencl", "laplace3d"), ("opencl", "helmholtz2d-recurrence"),
    ("opencl", "biharmonic2d"), ("opencl", "stokeslet2d"),
])
def test_taylor_engine_routes_agree(backend, case):
    dim, kw = _taylor_case(case)
    tname = "graded" if (dim == 2 or case == "laplace3d") else "one"
    plan, w, f = _problem(tname, dim, 4)
    dtype = np.complex128 if "helmholtz" in case else np.float64
    engines = []

    def make(route):
        engines.append(make_taylor_m2l_solver(
            _queue(), plan, quad_order=4, precision="fp64", backend=backend,
            dtype=dtype, unequal_lists=route, **kw,
        ))
        return engines[-1]

    _compare_routes(make, w, f.astype(dtype), 1e-12)
    if case.endswith("-recurrence"):
        assert engines[-1].basis_kind == "recurrence"
    level = int(plan.geometry.box_levels.max())
    for kind in (3, 4):
        assert len(find_box_symmetries(
            engines[-1]._unequal_level_modes(kind, level).modes, dim, 4
        )) == TAYLOR_CASES[case]


@pytest.mark.parametrize(("backend", "precision"), [
    pytest.param("loopty-c", "fp32", marks=needs_c),
    pytest.param("loopty-c", "fp16_mixed", marks=needs_c),
    ("opencl", "fp32"),
])
def test_taylor_engine_single_precision(backend, precision):
    plan, w, f = _problem("random", 3, 3)
    _compare_routes(
        lambda route: make_taylor_m2l_solver(
            _queue(), plan, quad_order=3, tol=1e-4, precision=precision,
            backend=backend, unequal_lists=route,
        ),
        w, f, ROUNDING[precision],
    )
    gc.collect()


@pytest.mark.parametrize(("backend", "kernel_type"), [
    pytest.param("loopty-c", "yukawa", marks=needs_c),
    pytest.param("loopty-c", "helmholtz", marks=needs_c),
    pytest.param("loopty-c", "laplace", marks=needs_c),
    ("opencl", "helmholtz"),
])
def test_taylor_engine_in_1d(backend, kernel_type):
    plan, pts, w = build_1d_dyadic_plan(
        _queue(), quad_order=5, level=4,
        refine_predicate=lambda ctr, _ext, lev: lev < 5 and abs(ctr) < 0.35,
    )
    dtype = np.complex128 if kernel_type == "helmholtz" else np.float64
    kkw = {"yukawa": {"lam": 2.0}, "helmholtz": {"k": 3.0}}.get(kernel_type)
    rep = _compare_routes(
        lambda route: make_taylor_m2l_solver(
            _queue(), plan, quad_order=5, kernel=None, kernel_type=kernel_type,
            kernel_extra_kwargs=kkw,
            tol=1e-9, m2l_mode="svd", precision="fp64", pde_conforming=False,
            dtype=dtype, backend=backend, unequal_lists=route,
        ),
        w, np.sin(2.7 * pts + 1.0).astype(dtype), 1e-12,
    )
    assert max(rep.n_matrices) == 1


class _DriftKernel:
    dim, is_complex_valued = 3, False

    def __init__(self, vel: tuple[float, float, float]) -> None:
        self.vel, self.kappa = vel, math.sqrt(1.0 + 0.25 * sum(v * v for v in vel))

    def get_expression(self, d: Any) -> Any:
        r = sp.sqrt(sum(d[i] ** 2 for i in range(3)))
        drift = sum(self.vel[i] * d[i] for i in range(3))
        return sp.exp(-0.5 * drift - self.kappa * r) / r

    def get_global_scaling_const(self) -> float:
        return 1.0 / (4.0 * math.pi)

    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        _ = dist_vec
        return expr


@pytest.mark.parametrize(("backend", "vel"), [
    pytest.param("loopty-c", (0.0, 0.0, 0.7), marks=needs_c),
    pytest.param("loopty-c", (0.5, -0.3, 0.7), marks=needs_c),
    ("opencl", (0.5, -0.3, 0.7)),
])
def test_taylor_engine_with_a_drift_term(backend, vel):
    plan, w, f = _problem("one", 3, 4)
    terms = {(2, 0, 0): 1.0, (0, 2, 0): 1.0, (0, 0, 2): 1.0, (0, 0, 0): -1.0}
    for ax, v in enumerate(vel):
        if v:
            terms[tuple(int(i == ax) for i in range(3))] = v
    mk = lambda route: make_taylor_m2l_solver(  # noqa: E731
        _queue(), plan, quad_order=4, kernel=_DriftKernel(vel), order=8, tol=1e-6,
        precision="fp64", pde_terms=terms, backend=backend, unequal_lists=route,
    )
    ref = _far_field(mk("stored"), w, f)
    assert _rel(_far_field(mk("symmetric"), w, f), ref) < 1e-12


@needs_c
@pytest.mark.parametrize(("case", "precision"), [
    ("laplace3d-monomial", "fp64"), ("laplace3d-monomial", "fp32"),
    ("biharmonic2d", "fp64"),
])
def test_batched_right_hand_sides(case, precision, monkeypatch):
    from volumential.fmm.taylor_m2l import _batch_native_c as batch

    dim, kw = _taylor_case(case)
    if precision == "fp32":
        kw["tol"] = 1e-4
    plan, w, f = _problem("random", dim, 4)
    fs = np.stack([f, f**2 - 0.1, np.cos(3.0 * f), f - 0.5])
    chunks: list[int] = []
    batched = batch._run_chunk_solve_batch_native_c

    def _cnt(eng, sw, *a, **k):
        chunks.append(sw.shape[1])
        return batched(eng, sw, *a, **k)

    monkeypatch.setattr(batch, "_run_chunk_solve_batch_native_c", _cnt)
    mk = lambda route: make_taylor_m2l_solver(  # noqa: E731
        _queue(), plan, quad_order=4, precision=precision, backend="loopty-c",
        unequal_lists=route, **kw,
    )
    symmetric, stored = mk("symmetric"), mk("stored")
    single = np.stack([_far_field(symmetric, w, g) for g in fs])
    for n_rhs, cap, expected in ((3, None, [3]), (3, 2, [2]), (4, 2, [2, 2])):
        pots = []
        for eng in (symmetric, stored):
            chunks.clear()
            g = fs[:n_rhs]
            pots.append(
                eng.solve_batch(w * g, g, exclude_list1=True, max_k_chunk=cap)
            )
            assert chunks == expected
        assert _rel(pots[0], pots[1]) < ROUNDING[precision]
        assert _rel(pots[0], single[:n_rhs]) < ROUNDING[precision]
    assert min(symmetric.unequal_lists_report().n_pairs) > 0


@needs_c
def test_whole_solve_of_a_gaussian(shared_table_cache):
    queue, q = _queue(), 6
    plan, w, f, exact = _gaussian_problem(queue, q)
    table = shared_table_cache(3, "Laplace", q, root_extent=1.0, queue=queue)
    pots = []
    for route in ("auto", "stored"):
        eng = make_exp_m2l_solver(
            queue, plan, quad_order=q, near_field_table=table, tol=1e-7,
            backend="loopty-c", unequal_lists=route,
        )
        pots.append(np.asarray(to_host(queue, eng.solve(w * f, f))))
    assert eng.unequal_lists_report().n_pairs[0] > 0
    assert _rel(pots[0], pots[1]) < 1e-13 and _rel(pots[0], exact) < 2e-4


@pytest.mark.parametrize("config", [ExpM2LConfig, TaylorM2LConfig])
def test_unknown_route_raises(config):
    with pytest.raises(ValueError, match="unequal_lists"):
        config(unequal_lists="fast")


@pytest.mark.parametrize("avx512", [False, True])
def test_tiles_fit_the_registers_of_the_host(avx512, monkeypatch):
    from volumential._runtime import host as host_mod
    from volumential._runtime.host import host_has_avx512
    from volumential.fmm._list1_fold_exec import _host_tile_rows

    flags = frozenset({"avx2", "fma", "avx512f"} if avx512 else {"avx2", "fma"})
    monkeypatch.setattr(host_mod, "_host_cpu_flags", lambda: flags)
    assert host_has_avx512() is avx512
    assert native_c_panel_width(np.float64) == (16 if avx512 else 8)
    assert native_c_panel_width(np.float32) == (32 if avx512 else 16)
    assert _host_tile_rows() == (12 if avx512 else 6)


@pytest.mark.parametrize("make", [aligned_empty, aligned_zeros])
def test_arrays_start_on_a_cache_line(make):
    for dtype in (np.float32, np.float64):
        for shape in ((0,), (7,), (3, 5, 16)):
            arr = make(shape, dtype)
            assert (arr.shape, arr.dtype) == (shape, np.dtype(dtype))
            assert not arr.size or arr.ctypes.data % 64 == 0
            assert make is aligned_empty or not arr.any()


def test_auto_rule():
    assert resolve_unequal_lists_route("auto", backend="loopty-c")[0] == "symmetric"
    assert resolve_unequal_lists_route("auto", backend="opencl")[0] == "stored"
    for route in ("stored", "symmetric"):
        for backend in ("loopty-c", "opencl"):
            assert resolve_unequal_lists_route(route, backend=backend)[0] == route


@needs_c
def test_uniform_tree_builds_no_plan():
    queue = _queue()
    mesh = MeshGen3D(3, 3, a=0.0, b=1.0, queue=queue)
    tree = build_particle_tree_from_box_tree(
        PyOpenCLArrayContext(queue), mesh.boxtree, mesh.get_q_points()
    )
    w = np.asarray(mesh.get_q_weights())
    for make in (make_exp_m2l_solver, make_taylor_m2l_solver):
        eng = make(queue, tree, quad_order=3, tol=1e-3, backend="loopty-c")
        assert np.all(np.isfinite(_far_field(eng, w, np.ones_like(w))))
        rep = eng.unequal_lists_report()
        assert (rep.route, rep.total_bytes) == ("symmetric", 0)
        assert rep.reason.startswith("auto")


@pytest.mark.parametrize(("kind", "target", "wg", "dtype"), [
    ("take_modes", "c", 1, np.float64), ("add_modes", "c", 1, np.float64),
    ("take_nodes", "c", 1, np.float64), ("add_nodes", "c", 1, np.float64),
    ("sources", "c", 1, np.float64), ("products", "c", 1, np.float64),
    ("targets", "c", 1, np.float64), ("products", "c", 1, np.float32),
    ("take_modes", "opencl", 32, np.float64), ("sources", "opencl", 32, np.float64),
    ("products", "opencl", 32, np.float64), ("targets", "opencl", 32, np.float32),
    ("products", "opencl", 1, np.float32),
])
def test_schedules_are_checked(kind, target, wg, dtype):
    sched: Schedule = unequal_schedule(
        kind, np.dtype(dtype).str, target=target, rows=6 if target == "c" else 4,
        wg=wg, width=8,
    )
    ok, reason = sched.buildable
    assert ok, reason
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]
