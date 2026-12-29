# SPDX-License-Identifier: MIT
"""Tests of the plane-wave route for List 3 and List 4.

The references are sums and integrals of ``1/r`` and of the expansion functions at
every pair, and the symmetric or stored route inside a solver.
"""

from __future__ import annotations

import gc
import math
from functools import lru_cache
from typing import Any

import mpmath as mp
import numpy as np
import pytest
from lanky.ledger import Status

import sumpy.kernel as sk

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm import (
    _unequal_waves_exec as ex,
    unequal_lists as ul,
    unequal_waves as uw,
)
from volumential.fmm._unequal_waves_kernels import wave_schedule
from volumential.fmm.exp_m2l import (
    ExpM2LConfig,
    eval_regular_solid_harmonics,
    eval_singular_solid_harmonics,
    make_exp_m2l_solver,
    select_exp_m2l_order,
)
from volumential.fmm.native_driver import to_host
from volumential.fmm.taylor_m2l import make_taylor_m2l_solver
from volumential.fmm.unequal_lists import resolve_unequal_lists_route


try:
    from test_unequal_lists import (
        BACKENDS,
        _far_field,
        _model_boxes,
        _problem,
        _queue,
        _rel,
        needs_c,
    )
except ImportError:
    from test.test_unequal_lists import (
        BACKENDS,
        _far_field,
        _model_boxes,
        _problem,
        _queue,
        _rel,
        needs_c,
    )


@pytest.fixture(scope="module", autouse=True)
def _teardown():
    yield
    _problem.cache_clear()
    _model.cache_clear()
    _queue.cache_clear()
    gc.collect()


# {{{ matrices


@pytest.mark.parametrize("q", [1, 2, 8, 20])
def test_moments_against_mpmath(q):
    """The moments are integrals of the Lagrange basis on the Gauss nodes."""
    k = np.array([0.0, 1e-3, 0.7, 6.0, 31.0])
    cos, sin, grow = uw.exponential_moments(q, k)
    x, w = np.polynomial.legendre.leggauss(q)
    with mp.workdps(40):
        nodes = [mp.findroot(lambda y: mp.legendre(q, y), t) for t in x]
        for a in {0, q // 2, q - 1}:
            others = [b for b in range(q) if b != a]

            def basis(y, a=a, others=others):
                return mp.fprod(
                    (y - nodes[b]) / (nodes[a] - nodes[b]) for b in others
                )

            cells = mp.linspace(-1, 1, 9)
            for i, kk in enumerate(map(float, k)):
                for got, fun in (
                    (cos, lambda y, s=kk: mp.cos(s * y)),
                    (sin, lambda y, s=kk: mp.sin(s * y)),
                    (grow, lambda y, s=kk: mp.exp(s * (y - 1))),
                ):
                    want = mp.quad(lambda y, f=fun: basis(y) * f(y), cells)
                    assert abs(got[i, a] - float(want / mp.mpf(w[a]))) < 3e-13


def test_directions():
    """Every position has one axis, and offsets off the list are refused."""
    coords, _ = _model_boxes(3)
    offset = 2 * (2 * coords[:1] + 1) - (2 * coords[1:] + 1)
    axis, side, shift = uw.wave_directions(offset)
    assert np.bincount(axis).tolist() == [72, 48, 32]
    assert np.all((shift >= 0) & (shift < 36))
    np.testing.assert_array_equal(uw.wave_directions(-offset)[1], 1 - side)
    for bad in ([1, 1, 3], [7, 1, 1], [5, 2, 1]):
        with pytest.raises(ValueError, match="2:1 balanced"):
            uw.wave_directions(np.array([bad]))


# }}}


# {{{ all positions


def _grid(x: np.ndarray) -> np.ndarray:
    return np.stack([g.ravel() for g in np.meshgrid(x, x, x, indexing="ij")], axis=1)


@lru_cache(maxsize=4)
def _model(kind: int, q: int) -> tuple[np.ndarray, ...]:
    """Data and exact potentials for one large leaf and all 152 small boxes.

    In List 3 random charges sit in the small boxes, and the potential is that at
    the nodes of the leaf. In List 4 a polynomial density lives on the leaf, and the
    potential is that at points in the small boxes.
    """
    coords, _ = _model_boxes(3)
    rng = np.random.default_rng(q)
    small = coords[1:] + 0.5
    pts = rng.uniform(-0.5, 0.5, (len(small), 6, 3))  # relative to the centers
    charge = rng.uniform(0.5, 1.5, (len(small), 6))
    x = np.polynomial.legendre.leggauss(q)[0]
    center = 2.0 * coords[0] + 1.0
    far = (small[:, None] + pts).reshape(-1, 3)
    if kind == 3:
        nodes = center + _grid(x)
        dist = np.linalg.norm(nodes[:, None] - far, axis=2)
        return pts, charge, (1.0 / dist) @ charge.ravel(), nodes - center
    density = rng.uniform(-1.0, 1.0, (q, q, q)) + 1.0
    fine, wt = np.polynomial.legendre.leggauss(32)
    leg = np.polynomial.legendre.legvander
    interp = leg(fine, q - 1) @ np.linalg.inv(leg(x, q - 1))
    dens = np.einsum("ai,bj,ck,ijk->abc", interp, interp, interp, density)
    dens = (dens * np.einsum("a,b,c->abc", wt, wt, wt)).ravel()
    nodes = center + _grid(fine)
    pot = [dens @ (1.0 / np.linalg.norm(nodes - y, axis=1)) for y in far]
    return pts, density.ravel(), np.array(pot), None


def _run(kind, q, tol, dtype, backend="loopty-c", order=None):
    """Return the potentials of the plane-wave route on the model boxes.

    The order is high enough for the exact potential, so that the error is that of
    the plane waves.
    """
    dt = np.dtype(dtype)
    order = select_exp_m2l_order(tol) if order is None else order
    pts, data, exact, _ = _model(kind, q)
    coords, levels = _model_boxes(3)
    n_small = len(pts)
    tables = uw.build_wave_tables(order, q, tol, ex.wave_panel_width(dt), dt.str)
    wts = np.prod(
        np.stack(np.meshgrid(*[np.polynomial.legendre.leggauss(q)[1]] * 3)), axis=0
    ).ravel()
    node = np.random.default_rng(1).permutation(q**3)[None, :]
    plan = uw.build_wave_plan(
        kind,
        small=np.arange(1, n_small + 1),
        large=np.zeros(n_small, dtype=np.int64),
        coords=coords,
        levels=levels,
        level_starts=np.array([0, 0, 0, 0, 1, n_small + 1]),
        level_scale=lambda lev: 0.3,
        node_index=lambda boxes: node[boxes],
        tables=tables,
        dtype=dt,
        tile=ex.TILE_TASKS,
        max_tasks=ex.max_tasks(tables, kind, dt, native_c=backend == "loopty-c"),
    )
    reg = eval_regular_solid_harmonics(order, *pts.reshape(-1, 3).T)
    reg = np.asarray(reg).reshape(n_small, -1, (order + 1) ** 2)
    if kind == 3:
        modes = np.einsum("bk,bkn->bn", data, reg).astype(dt)
        values = np.zeros(q**3, dtype=dt)
    else:
        modes = np.zeros((n_small, (order + 1) ** 2), dtype=dt)
        values = np.empty(q**3, dtype=dt)
        values[node[0]] = data * wts
    if backend == "loopty-c":
        ex.WaveCRunner(plan).apply([[modes] * 5], [values])
    else:
        import pyopencl.array as cla

        runner = ex.WaveOpenCLRunner(plan, _queue())
        if backend == "opencl-groups":
            if _queue().device.max_work_group_size < 128:
                pytest.skip("device has small work groups")
            runner._wg = 32
        dev = [cla.to_device(_queue(), a) for a in (modes, values)]
        runner.run(_queue(), [[dev[0]] * 5], [dev[1]]).wait()
        modes, values = (np.asarray(to_host(_queue(), a)) for a in dev)
    if kind == 3:
        return values[node[0]].astype(np.float64) / 0.3, exact
    got = np.einsum("bn,bkn->bk", modes.astype(np.float64), reg).ravel()
    return got / 0.3, exact


#: Order of the expansions whose own error is far below each tolerance.
HIGH_ORDER = {1e-4: 18, 1e-7: 30, 1e-10: 42}


@needs_c
@pytest.mark.parametrize(
    ("q", "kind", "tol"),
    [
        (3, 3, 1e-4),
        (3, 4, 1e-4),
        (4, 3, 1e-7),
        (7, 4, 1e-7),
        (8, 3, 1e-10),
        (8, 4, 1e-10),
        (11, 3, 1e-4),
        (12, 4, 1e-7),
        (15, 3, 1e-10),
        (16, 4, 1e-4),
        (20, 3, 1e-7),
        (20, 4, 1e-10),
    ],
)
def test_all_quadrature_orders(q, kind, tol):
    """All 152 positions against direct sums and integrals of ``1/r``."""
    got, exact = _run(kind, q, tol, np.float64, order=HIGH_ORDER[tol])
    assert _rel(got, exact) < tol
    assert np.max(np.abs(got - exact)) < tol * np.max(np.abs(exact))


@needs_c
@pytest.mark.parametrize(
    ("q", "kind", "tol"),
    [
        (3, 3, 1e-4),
        (4, 4, 1e-7),
        (8, 3, 1e-7),
        (11, 4, 1e-4),
        (16, 3, 1e-4),
        (20, 4, 1e-7),
    ],
)
def test_all_quadrature_orders_in_single_precision(q, kind, tol):
    """Single precision reaches the tolerance or its own rounding."""
    got, exact = _run(kind, q, tol, np.float32, order=HIGH_ORDER[1e-4])
    assert _rel(got, exact) < max(tol, 3e-6)


@pytest.mark.parametrize(
    ("backend", "dtype", "kind", "q"),
    [
        ("opencl", np.float64, 3, 4),
        ("opencl", np.float64, 4, 7),
        ("opencl", np.float32, 3, 7),
        ("opencl-groups", np.float64, 4, 4),
        ("opencl-groups", np.float32, 3, 4),
        ("opencl-groups", np.float32, 4, 7),
    ],
)
def test_opencl_agrees(backend, dtype, kind, q):
    """OpenCL, also with work groups of 32, gives the same numbers as the sums."""
    got, exact = _run(kind, q, 1e-7, dtype, backend, order=18)
    assert _rel(got, exact) < (3e-7 if dtype == np.float64 else 3e-6)
    if native_c_available():
        same, _ = _run(kind, q, 1e-7, dtype, order=18)
        assert _rel(got, same) < (1e-13 if dtype == np.float64 else 2e-6)


@needs_c
@pytest.mark.parametrize("kind", [3, 4])
@pytest.mark.parametrize("q", [1, 2])
def test_smallest_orders(kind, q):
    """Leaves with one or eight nodes and expansions of order two."""
    got, _ = _run(kind, q, 1e-7, np.float64, order=2)
    if kind == 3:
        pts, data, _, nodes = _model(kind, q)
        coords, _ = _model_boxes(3)
        reg = np.asarray(eval_regular_solid_harmonics(2, *pts.reshape(-1, 3).T))
        mult = np.einsum("bk,bkn->bn", data, reg.reshape(len(pts), 6, -1))
        rel = 2.0 * coords[0] + 1.0 - (coords[1:] + 0.5)
        want = sum(
            eval_singular_solid_harmonics(2, *(nodes + r).T) @ m
            for r, m in zip(rel, mult, strict=True)
        )
        assert _rel(got, want) < 1e-7
    else:
        assert _rel(got, _model(kind, q)[2]) < 2e-2


# }}}


# {{{ batches and memory


def _random_pairs(
    n_large: int, every: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return small boxes, leaves and positions; a leaf has 152 / *every* of them."""
    coords, _ = _model_boxes(3)
    offset = 2 * (2 * coords[:1] + 1) - (2 * coords[1:] + 1)
    offset = offset[::every]
    large = np.repeat(np.arange(n_large), len(offset))
    # Neighbouring leaves share half of their small boxes.
    small = np.arange(large.size) - len(offset) // 2 * large
    pos = np.concatenate(
        [np.ones((large.size, 1), dtype=int), np.tile(offset, (n_large, 1))], axis=1
    )
    return small, large, pos


@pytest.mark.parametrize(
    ("kind", "n_large", "most"),
    [
        (3, 1, (36, 6)),
        (3, 7, (200, 36)),
        (3, 120, (60, 200)),
        (3, 120, (200, 200)),
        (4, 1, (200, 36)),
        (4, 7, (36, 6)),
        (4, 120, (60, 200)),
        (4, 120, (200, 200)),
    ],
)
def test_batches(kind, n_large, most):
    """Each pair is in one batch, and no batch has more tasks than allowed."""
    small, large, pos = _random_pairs(n_large)
    batches = uw.build_wave_batches(kind, small, large, pos, tile=6, max_tasks=most)
    offset = pos[:, 1:] if kind == 3 else -pos[:, 1:]
    seen = []
    for bat in batches:
        assert bat.src_box.size <= most[0] // 6 * 6
        assert bat.n_tgt <= most[1] // 6 * 6
        assert bat.src_box.size % 6 == bat.n_tgt % 6 == 0
        box = np.full(bat.n_tgt, -1)
        side = np.zeros(bat.n_tgt, dtype=int)
        for s, (task, target) in enumerate(bat.receivers):
            assert np.unique(target).size == target.size
            box[task], side[task] = target, s
        np.testing.assert_array_equal(bat.src_side[bat.src], side[bat.tgt])
        seen.append(
            np.stack(
                [
                    bat.src_box[bat.src],
                    box[bat.tgt],
                    np.full(bat.src.size, bat.axis),
                    side[bat.tgt],
                    *bat.shift,
                ]
            )
        )
    axis, side, shift = uw.wave_directions(offset)
    ends = (small, large) if kind == 3 else (large, small)
    want = np.stack([*ends, axis, side, *shift.T])
    got = np.concatenate(seen, axis=1)
    order = [np.lexsort(a) for a in (got, want)]
    np.testing.assert_array_equal(got[:, order[0]], want[:, order[1]])
    # With all its pairs in one place, a target is received once per direction.
    assert sum(b.src.size for b in batches) == small.size


@pytest.mark.parametrize(
    ("native_c", "dtype", "kind", "q", "tol", "order"),
    [
        (True, np.float64, 3, 4, 1e-4, 9),
        (True, np.float64, 3, 20, 1e-4, 9),
        (True, np.float64, 4, 20, 1e-4, 9),
        (True, np.float32, 4, 16, 1e-10, 20),
        (False, np.float64, 3, 16, 1e-10, 20),
        (False, np.float32, 4, 4, 1e-4, 9),
    ],
)
def test_work_memory_does_not_grow_with_the_tree(
    native_c, dtype, kind, q, tol, order, monkeypatch
):
    """Each work array stays below the limit, however many pairs there are.

    At high order the largest arrays are not the waves but those between two steps
    of a leaf. Leaves with few small boxes each make batches with many leaves.
    """
    monkeypatch.setattr(ex, "host_threads", lambda: 4)
    monkeypatch.setattr(ex, "_DEVICE_WAVE_BYTES", 4 * ex._WAVE_BYTES)
    limit = 4 * ex._WAVE_BYTES
    dt = np.dtype(dtype)
    tables = uw.build_wave_tables(order, q, tol, ex.wave_panel_width(dt), dt.str)
    most = ex.max_tasks(tables, kind, dt, native_c=native_c)
    assert min(most) >= 36
    totals = []
    for n_large in (5000, 15000):
        small, large, pos = _random_pairs(n_large, every=19)
        batches = uw.build_wave_batches(
            kind, small, large, pos, tile=ex.TILE_TASKS, max_tasks=most
        )
        ends = [(small.max() + 1, (order + 1) ** 2), (n_large, q**3)]
        (n_src, n_in), (n_tgt, n_out) = ends if kind == 3 else ends[::-1]
        plan = uw.WavePlan(
            kind, dt, small.size, n_src, n_tgt, n_in, n_out,
            np.zeros((1, 1), np.int32), (), np.zeros(0), tables, batches,
        )  # fmt: skip
        work = ex._work_sizes(plan)
        used = {k: n * dt.itemsize for k, n in work.items() if k not in "xy"}
        assert set(used) == {"w", "v", "a", "b"}
        assert max(used.values()) <= limit
        totals.append(sum(used.values()))
    assert totals[1] <= 1.05 * totals[0]
    if q == 20 and dt == np.float64:
        # The leaves fill the arrays between two steps, but not half of their waves.
        assert used["a"] > 0.9 * limit
        assert used["v" if kind == 3 else "w"] < 0.5 * limit


# }}}


# {{{ engine


def _solver(plan, q, tol, route, backend="loopty-c", **kw):
    return make_exp_m2l_solver(
        _queue(),
        plan,
        quad_order=q,
        tol=tol,
        backend=backend,
        unequal_lists=route,
        **kw,
    )


@pytest.mark.parametrize(
    ("backend", "tree", "precision", "tol", "bound"),
    [
        pytest.param("loopty-c", "graded", "fp64", 1e-4, 1e-5, marks=needs_c),
        pytest.param("loopty-c", "one", "fp64", 1e-7, 1e-8, marks=needs_c),
        pytest.param("loopty-c", "one", "fp64", 1e-10, 1e-11, marks=needs_c),
        pytest.param("loopty-c", "one", "fp32", 1e-4, 1e-5, marks=needs_c),
        pytest.param("loopty-c", "random", "fp16_mixed", 1e-4, 1e-5, marks=needs_c),
        ("opencl", "one", "fp64", 1e-10, 1e-11),
        ("opencl", "graded", "fp64", 1e-7, 1e-8),
        ("opencl", "random", "fp32", 1e-4, 1e-5),
        ("opencl", "one", "fp16_mixed", 1e-4, 1e-5),
    ],
)
def test_solver_agrees_with_the_symmetric_route(
    backend, tree, precision, tol, bound
):
    """The far field changes by less than the tolerance, on repeated solves too.

    The symmetric route upsamples the density of List 4 more than by default, since
    the waves of a density are exact.
    """
    plan, w, f = _problem(tree, 3, 4)
    waves = _solver(plan, 4, tol, "planewave", backend, precision=precision)
    other = _solver(
        plan, 4, tol, "symmetric", backend, precision=precision, list4_upsampling=3.0
    )
    ref = _far_field(other, w, f)
    assert _rel(_far_field(waves, w, f), ref) < bound
    assert _rel(_far_field(waves, w, f), ref) < bound
    new, old = waves.unequal_lists_report(), other.unequal_lists_report()
    assert (new.route, new.reason) == ("planewave", "requested")
    assert new.n_pairs == old.n_pairs
    assert min(new.n_pairs) > 0
    assert new.n_matrices == (0, 0)
    assert min(new.matrix_bytes, new.index_bytes, new.work_bytes) > 0
    del waves, other
    gc.collect()


@pytest.mark.parametrize("backend", BACKENDS)
def test_refusals(backend):
    """An explicit choice raises where the route does not exist."""
    plan, _, _ = _problem("one", 3, 4)
    common: dict[str, Any] = {
        "quad_order": 4,
        "tol": 1e-4,
        "backend": backend,
        "unequal_lists": "planewave",
    }
    with pytest.raises(ValueError, match="needs the 3D Laplace kernel"):
        make_exp_m2l_solver(
            _queue(),
            plan,
            kernel=sk.YukawaKernel(3),
            kernel_extra_kwargs={"lam": 2.0},
            **common,
        )
    with pytest.raises(ValueError, match="needs the 3D Laplace kernel"):
        make_taylor_m2l_solver(_queue(), plan, kernel=sk.LaplaceKernel(3), **common)
    with pytest.raises(ValueError, match="unknown unequal_lists"):
        ExpM2LConfig(unequal_lists="waves")
    with pytest.raises(ValueError, match="needs the 3D Laplace kernel"):
        resolve_unequal_lists_route("planewave", backend=backend)


@needs_c
def test_auto_takes_plane_waves_where_they_are_faster(monkeypatch):
    """The choice depends on order, kernel and pairs, and the report says why."""
    plan, w, f = _problem("one", 3, 8)
    cases: list[tuple[dict[str, Any], str, str]] = [
        ({}, "planewave", "measured faster"),
        (
            {
                "kernel": sk.YukawaKernel(3),
                "kernel_extra_kwargs": {"lam": 2.0},
            },
            "symmetric",
            "3D Laplace kernel",
        ),
    ]
    for kw, route, reason in cases:
        eng = _solver(plan, 8, 1e-7, "auto", **kw)
        _far_field(eng, w, f)
        rep = eng.unequal_lists_report()
        assert rep.route == route
        assert reason in rep.reason
        assert min(rep.n_pairs) > 0

    ref = _far_field(_solver(plan, 8, 1e-7, "symmetric"), w, f)
    with monkeypatch.context() as patch:
        patch.setattr(ul, "_WAVE_MAX_WORK", 0.0)
        eng = _solver(plan, 8, 1e-7, "auto")
        assert _rel(_far_field(eng, w, f), ref) < 1e-13
        rep = eng.unequal_lists_report()
        assert (rep.route, max(rep.n_matrices)) == ("symmetric", 12)
        assert "too many operations" in rep.reason
    with monkeypatch.context() as patch:

        def unbalanced(offset):
            raise uw.UnbalancedTreeError

        patch.setattr(uw, "wave_directions", unbalanced)
        eng = _solver(plan, 8, 1e-7, "auto")
        assert _rel(_far_field(eng, w, f), ref) < 1e-13
        assert "2:1 balanced" in eng.unequal_lists_report().reason
        with pytest.raises(ValueError, match="2:1 balanced"):
            _far_field(_solver(plan, 8, 1e-7, "planewave"), w, f)

    route, reason = resolve_unequal_lists_route(
        "auto", backend="loopty-c", waves=True, quad_order=7
    )
    assert route == "symmetric"
    assert "from 8 nodes" in reason
    for waves in (True, False):
        found = resolve_unequal_lists_route(
            "auto", backend="opencl", waves=waves, quad_order=12
        )
        assert found[0] == "stored"


def test_unbalanced_pairs_are_refused():
    """Pairs of a tree that is not 2:1 balanced have no plane waves."""
    with pytest.raises(ValueError, match="2:1 balanced"):
        uw.build_wave_batches(
            3,
            np.array([0]),
            np.array([0]),
            np.array([[2, 7, 1, 1]]),
            tile=6,
            max_tasks=200,
        )


@needs_c
@pytest.mark.parametrize("q", [6, 9])
def test_whole_solve_of_a_gaussian(q, shared_table_cache):
    """The solve with the near field gives the exact potential of a Gaussian."""
    queue, rate = _queue(), 80.0
    plan, w, _ = _problem("one", 3, q)
    tree = plan.traversal.tree
    ids = np.asarray(to_host(queue, tree.user_source_ids))
    pts = np.empty((ids.size, 3))
    pts[ids] = np.stack([to_host(queue, x) for x in tree.sources], axis=1)
    r = np.linalg.norm(pts - 0.45, axis=1)
    f = np.exp(-rate * r**2)
    erf = np.array([math.erf(math.sqrt(rate) * x) for x in r])
    exact = (math.pi / rate) ** 1.5 * erf / (4.0 * math.pi * r)
    table = shared_table_cache(3, "Laplace", q, root_extent=1.0, queue=queue)
    err = []
    for route in ("planewave", "symmetric"):
        eng = _solver(plan, q, 1e-9, route, near_field_table=table)
        err.append(_rel(np.asarray(to_host(queue, eng.solve(w * f, f))), exact))
    assert err[0] < {6: 2e-4, 9: 2e-6}[q]
    assert err[0] < 1.01 * err[1]


# }}}


# {{{ schedules


@pytest.mark.parametrize(
    ("kind", "dtype", "target", "wg"),
    [
        ("take", "<f8", "c", 1),
        ("factor", "<f8", "c", 1),
        ("combine", "<f8", "c", 1),
        ("shift", "<f8", "c", 1),
        ("add", "<f8", "c", 1),
        ("combine", "<f4", "c", 1),
        ("factor", "<f8", "opencl", 32),
        ("combine", "<f4", "opencl", 32),
        ("shift", "<f4", "opencl", 1),
    ],
)
def test_schedules_have_no_refuted_facts(kind, dtype, target, wg):
    """Every schedule passes its checks."""
    width = ex.wave_panel_width(dtype)
    for terms in (2, 4) if kind == "combine" else (2,):
        sched = wave_schedule(
            kind,
            dtype,
            target=target,
            rows=ex.TILE_TASKS,
            wg=wg,
            width=width,
            terms=terms,
        )
        ok, reason = sched.buildable
        assert ok, reason
        assert not [fact for fact in sched.facts() if fact.status is Status.REFUTED]


# }}}
