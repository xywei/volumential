# SPDX-License-Identifier: MIT
"""Compiled calls that are checked once and made again on the same arrays."""

from __future__ import annotations

import copy
import gc
import linecache
import pickle
import sys
import threading
import weakref
from functools import lru_cache
from typing import Any

import numpy as np
import pytest

from volumential._runtime import native_c_backend as ncb


pytestmark = pytest.mark.skipif(
    not ncb.native_c_available(), reason="needs a C99 compiler"
)


# {{{ the steps of one driver


def _transpose(src: np.ndarray, out: np.ndarray, call: Any = None) -> None:
    """Fill *out* with the transpose of *src* in one compiled call."""
    knl = ncb._transpose_2d_native_c_kernel(src.dtype.str)
    call = call(knl) if call is not None else knl
    call(**dict(zip(knl._inner._term_param_names, (src, out), strict=True)))


def _driver(
    src: np.ndarray,
    out: np.ndarray,
    *,
    log: list[str],
    shift: float = 0.0,
    calls: ncb.DirectCalls = ncb.DIRECT_CALLS,
) -> None:
    """Zero *out*, fill it with the transpose of *src*, and add *shift*."""
    log.append("driver")
    calls.zero(out)
    _transpose(src, out, calls.on)
    if shift:
        calls.do(np.add, out, shift, out=out)


class _Log(list):
    """A list that is one object for the comparison of arguments."""


def _gather(src: np.ndarray, idx: np.ndarray, out: np.ndarray, call: Any) -> None:
    """Fill ``out[box, 0, node]`` with ``src[0, idx[box, node]]``."""
    knl = ncb._gather_leaf_particles_native_c_kernel(
        src.dtype.str, False, "", out.dtype.str
    )
    call(knl)(
        n_ch=1,
        n_pts=src.shape[1],
        n_q=idx.shape[1],
        values=src,
        gather_idx=idx,
        out=out,
    )


def _gather_driver(src, idx, out, *, calls=ncb.DIRECT_CALLS):
    _gather(src, idx, out, calls.on)


def test_later_runs_reuse_the_calls_and_see_new_values() -> None:
    calls, log = ncb.BoundCalls(), _Log()
    src, out = np.arange(12.0).reshape(3, 4), np.full((4, 3), np.nan)
    calls.run(_driver, src, out, log=log)
    np.testing.assert_array_equal(out, src.T)
    src[:] = 7.0 - src
    calls.run(_driver, src, out, log=log)
    np.testing.assert_array_equal(out, src.T)
    assert log == ["driver"]

    other = np.full((4, 3), np.nan)
    calls.run(_driver, src, other, log=log)
    np.testing.assert_array_equal(other, src.T)
    assert log == ["driver"] * 2


def test_keyword_arguments_count() -> None:
    calls, log = ncb.BoundCalls(), _Log()
    src, out = np.arange(6.0).reshape(2, 3), np.empty((3, 2))
    for shift, n_first in ((0.0, 1), (0.0, 1), (2.0, 2), (2.0, 2), (3.0, 3)):
        calls.run(_driver, src, out, log=log, shift=shift)
        np.testing.assert_array_equal(out, src.T + shift)
        assert len(log) == n_first
    calls.run(_driver, src, out, log=log)
    np.testing.assert_array_equal(out, src.T)


def test_another_driver_type_or_shape_is_a_first_run() -> None:
    calls, log = ncb.BoundCalls(), _Log()
    src, out = np.arange(12.0).reshape(3, 4), np.empty((4, 3))
    calls.run(_driver, src, out, log=log)

    def other(src, out, *, log, calls):
        log.append("other")
        calls.do(np.negative, src.T, out=out)

    calls.run(other, src, out, log=log)
    np.testing.assert_array_equal(out, -src.T)
    # The same memory as single precision, and as other shapes.
    words, res = src.view(np.float32), out.view(np.float32).reshape(8, 3)
    calls.run(_driver, words, res, log=log)
    np.testing.assert_array_equal(res, words.T)
    calls.run(_driver, src.reshape(4, 3), out.reshape(3, 4), log=log)
    np.testing.assert_array_equal(out.reshape(3, 4), src.reshape(4, 3).T)
    assert log == ["driver", "other", "driver", "driver"]


def test_work_that_cannot_be_kept_enters_the_driver_each_time() -> None:
    calls, log = ncb.BoundCalls(), _Log()

    def driver(src: np.ndarray, out: np.ndarray, *, calls: Any) -> None:
        calls.do_not_keep()
        _driver(src, out, log=log, calls=calls)

    src, out = np.arange(6.0).reshape(2, 3), np.empty((3, 2))
    for _ in range(2):
        out.fill(np.nan)
        calls.run(driver, src, out)
        np.testing.assert_array_equal(out, src.T)
    assert log == ["driver"] * 2


def test_a_kernel_called_past_the_recording_is_never_left_out() -> None:
    calls = ncb.BoundCalls()

    def driver(src: np.ndarray, out: np.ndarray, *, calls: Any) -> None:
        calls.zero(out)
        _transpose(src, out)

    src, out = np.arange(6.0).reshape(2, 3), np.empty((3, 2))
    for _ in range(3):
        calls.run(driver, src, out)
        np.testing.assert_array_equal(out, src.T)


def test_a_failed_first_run_is_not_kept() -> None:
    calls, log = ncb.BoundCalls(), _Log()
    src, bad = np.arange(6.0).reshape(2, 3), np.empty((3, 3))
    for _ in range(2):
        with pytest.raises(ValueError):
            calls.run(_driver, src, bad, log=log)
    assert log == ["driver"] * 2


def test_a_failed_later_run_drops_the_steps() -> None:
    calls, log = ncb.BoundCalls(), _Log()
    src, out = np.arange(6.0).reshape(2, 3), np.empty((3, 2))
    broken = []

    def step() -> None:
        if broken:
            raise RuntimeError("in a step")

    def driver(src, out, *, calls):
        calls.do(step)
        _driver(src, out, log=log, calls=calls)

    calls.run(driver, src, out)
    broken.append(1)
    with pytest.raises(RuntimeError, match="in a step"):
        calls.run(driver, src, out)
    broken.clear()
    out.fill(np.nan)
    calls.run(driver, src, out)
    np.testing.assert_array_equal(out, src.T)
    assert log == ["driver"] * 2


def test_a_bound_method_counts_with_its_object() -> None:
    class Writer:
        def __init__(self, value: float) -> None:
            self.value, self.entered = value, 0

        def fill(self, out: np.ndarray, *, calls: Any = ncb.DIRECT_CALLS) -> None:
            self.entered += 1
            calls.do(out.fill, self.value)

    calls, a, b, out = ncb.BoundCalls(), Writer(1.0), Writer(2.0), np.empty(3)
    for writer, entered in ((a, 1), (a, 1), (b, 1), (b, 1), (a, 2)):
        calls.run(writer.fill, out)
        np.testing.assert_array_equal(out, writer.value)
        assert writer.entered == entered


def test_index_arrays_cannot_change_after_binding() -> None:
    calls = ncb.BoundCalls()
    src = np.arange(5.0).reshape(1, 5)
    held = np.array([[4, 0], [1, 1], [2, 3]], dtype=np.int32)
    idx, out = held[1:], np.empty((2, 1, 2))
    calls.run(_gather_driver, src, idx, out)
    np.testing.assert_array_equal(out[:, 0], src[0, idx])
    for arr in (idx, held):
        with pytest.raises(ValueError, match="read-only"):
            arr[-1, 0] = 0
    # Values are free, and an index out of range is still found in a first run.
    src[:] = -src
    calls.run(_gather_driver, src, idx, out)
    np.testing.assert_array_equal(out[:, 0], src[0, idx])
    with pytest.raises((ValueError, IndexError)):
        calls.run(_gather_driver, src, np.array([[0, 5]], np.int32), out[:1])


# }}}


# {{{ what a solver keeps


def test_named_arrays_stay_and_results_are_copied() -> None:
    calls = ncb.SolverCalls()
    given = np.arange(6.0)
    with calls.solving():
        arr = calls.zeros("a", (2, 3), np.float64)
        assert not arr.any()
        assert calls.release(given) is given
        held = calls.hold("b", given, np.float32)
        assert calls.hold("b", held) is held
        arr[:] = 1.0
        parts = np.empty(2, dtype=object)
        parts[:] = [arr[0], given]
        res, both = calls.release(arr), calls.release(parts)
    with calls.solving():
        again = calls.zeros("a", (2, 3), np.float64)
        assert np.shares_memory(arr, again)
    np.testing.assert_array_equal(res, np.ones((2, 3)))
    np.testing.assert_array_equal(both[0], np.ones(3))
    assert both[1] is given
    # Outside of a solve there are only new arrays.
    assert not np.shares_memory(calls.zeros("a", (2, 3), np.float64), arr)
    assert not np.shares_memory(calls.empty("a", (2, 3), np.float64), arr)


def test_any_call_on_kept_arrays_is_kept_in_a_solve() -> None:
    calls = ncb.SolverCalls()
    src = np.arange(6.0).reshape(2, 3)

    def solve(values: np.ndarray) -> np.ndarray:
        with calls.solving():
            held = calls.hold("src", values)
            out = calls.empty("out", (3, 2), np.float64)
            _transpose(held, out)
            return calls.release(out)

    first = solve(src)
    (kept,) = calls._calls.values()
    second = solve(-src)
    assert next(iter(calls._calls.values())) is kept
    np.testing.assert_array_equal(first, src.T)
    np.testing.assert_array_equal(second, -src.T)
    # A call that writes to an array of the caller is not kept.
    mine = np.empty((3, 2))
    with calls.solving():
        _transpose(src, mine)
    np.testing.assert_array_equal(mine, src.T)
    assert len(calls._calls) == 1
    # A call that some solves did not use is dropped.
    for _ in range(calls.KEEP_SOLVES + 1):
        with calls.solving():
            pass
    assert not calls._calls


def test_a_failed_solve_leaves_no_state() -> None:
    calls = ncb.SolverCalls()
    with pytest.raises(RuntimeError), calls.solving():
        raise RuntimeError("in a solve")
    assert not calls.active
    assert ncb._KEEPING.calls is None
    # Two solvers, one inside the other.
    other = ncb.SolverCalls()
    with calls.solving():
        with other.solving(), other.solving():
            assert ncb._KEEPING.calls is other
        assert ncb._KEEPING.calls is calls
        assert not other.active


def test_copies_of_what_is_kept_start_empty() -> None:
    calls = ncb.SolverCalls()
    with calls.solving():
        out = calls.empty("out", (3, 2), np.float64)
        _transpose(calls.zeros("src", (2, 3), np.float64), out)
    assert calls._calls
    for new in (copy.deepcopy(calls), pickle.loads(pickle.dumps(calls))):
        assert not new._calls
        assert new.scratch.total_bytes == 0
    assert not copy.deepcopy(ncb.SolverCalls(enabled=False)).enabled


def _interrupt_solve(calls: Any, at: int) -> bool:
    """Interrupt an empty solve at its line number *at*; False if it has fewer.

    The lines ``try:`` and ``with ...:`` are left out. There, a trace function can
    raise between the instructions that a block protects, where Python itself looks
    for no signals.
    """
    lines = 0

    def local(frame: Any, event: str, arg: Any) -> Any:
        nonlocal lines
        text = linecache.getline(ncb.__file__, frame.f_lineno).strip()
        if event == "line" and not text.startswith(("try:", "with ")):
            lines += 1
            if lines == at:
                raise KeyboardInterrupt
        return local

    def trace(frame: Any, event: str, arg: Any) -> Any:
        code = frame.f_code
        ours = code.co_filename == ncb.__file__ and code.co_name == "solving"
        return local if ours else None

    before = sys.gettrace()
    try:
        sys.settrace(trace)
        with calls.solving():
            pass
    except KeyboardInterrupt:
        return True
    finally:
        sys.settrace(before)
    return False


def test_an_interrupt_at_any_line_of_a_solve_leaves_no_state() -> None:
    calls, at = ncb.SolverCalls(), 1
    while _interrupt_solve(calls, at):
        assert calls._thread is None, at
        assert getattr(ncb._KEEPING, "calls", None) is None, at
        assert _is_free(calls), at
        n_solve = calls._n_solve
        with calls.solving():
            assert calls.active
        assert calls._n_solve == n_solve + 1, at
        at += 1
    assert at > 9


def _is_free(calls: Any) -> bool:
    """Whether another thread could enter ``calls.solving()`` now."""
    free: list[bool] = []

    def attempt() -> None:
        free.append(calls._lock.acquire(blocking=False))
        if free[0]:
            calls._lock.release()

    thread = threading.Thread(target=attempt)
    thread.start()
    thread.join(30.0)
    return free[0]


@pytest.mark.parametrize("keep", [(True, True), (True, False), (False, True)])
def test_a_second_thread_waits(keep: tuple[bool, bool]) -> None:
    calls = ncb.SolverCalls()
    inside, order = threading.Event(), []

    def second() -> None:
        inside.set()
        with calls.solving(keep=keep[1]):
            order.append("second")

    with calls.solving(keep=keep[0]):
        assert calls.active == keep[0]
        thread = threading.Thread(target=second)
        thread.start()
        assert inside.wait(30.0)
        assert not _is_free(calls)
        order.append("first")
    thread.join(30.0)
    assert order == ["first", "second"]


def test_stage_bundle_adapters_use_native_c_kernel_call_hooks(
    unbound: list[str],
) -> None:
    """All StageBundle adapters route through NativeCKernel.__call__/call_once."""
    from volumential.fmm._exp_m2l_native_c._bundle import (
        _AdaptedBundledKernel,
        _BundledCKernel,
    )
    from volumential.fmm.pde_conforming._native_c import _StageKernelHandle

    for cls in (_BundledCKernel, _AdaptedBundledKernel, _StageKernelHandle):
        assert cls.__call__ is ncb.NativeCKernel.__call__
        assert cls.call_once is ncb.NativeCKernel.call_once

    class _StubHandle:
        def __init__(self, name: str) -> None:
            self.name = name
            self._written_names = frozenset({"out"})
            self._user_param_names = ("src", "out")
            self._term_params: dict[str, Any] = {}
            self._contract = None

        def __call__(self, *, src: np.ndarray, out: np.ndarray) -> None:
            np.multiply(src, 2.0, out=out)

        def bind(self, *, src: np.ndarray, out: np.ndarray) -> Any:
            return lambda: np.multiply(src, 2.0, out=out)

    stage = _StageKernelHandle(_StubHandle("stage_stub"))
    bundled = _BundledCKernel(_StubHandle("bundled_stub"), object())
    adapted = _AdaptedBundledKernel(
        _BundledCKernel(_StubHandle("adapted_stub"), object()),
        lambda kw: {"src": kw["x"], "out": kw["y"]},
        param_order=("x", "y"),
        written=frozenset({"y"}),
    )

    # Unbound calls outside SolverCalls must each fire NativeCKernel.call_once once.
    x = np.array([1.0, 2.0, 3.0])
    y = np.empty_like(x)
    unbound.clear()
    stage(src=x, out=y)
    np.testing.assert_array_equal(y, 2.0 * x)
    bundled(src=x, out=y)
    np.testing.assert_array_equal(y, 2.0 * x)
    adapted(x=x, y=y)
    np.testing.assert_array_equal(y, 2.0 * x)
    assert unbound == ["stage_stub", "bundled_stub", "adapted_stub"]

    # Inside SolverCalls, first call binds via _bind_fixed and repeat replays bound.
    calls = ncb.SolverCalls()
    for kern, kw_fn in (
        (stage, lambda a, b: {"src": a, "out": b}),
        (bundled, lambda a, b: {"src": a, "out": b}),
        (adapted, lambda a, b: {"x": a, "y": b}),
    ):
        unbound.clear()
        with calls.solving():
            a = calls.hold("a", x)
            b = calls.empty("b", x.shape, x.dtype)
            kern(**kw_fn(a, b))
            first = calls.release(b)
        assert unbound == [kern.name]
        np.testing.assert_array_equal(first, 2.0 * x)

        unbound.clear()
        with calls.solving():
            a = calls.hold("a", -x)
            b = calls.empty("b", x.shape, x.dtype)
            kern(**kw_fn(a, b))
            second = calls.release(b)
        assert unbound == []
        np.testing.assert_array_equal(second, -2.0 * x)


# }}}


# {{{ the uniform solver


def _uniform(tol: float = 1.0e-3, **kw: Any) -> Any:
    from volumential.fmm.fast_native_fmm import FastNativeVolumeFMM

    return FastNativeVolumeFMM(
        level=3, quad_order=4, kernel="laplace", tol=tol, **kw
    )


@pytest.mark.parametrize("tol", [1.0e-3, 1.0e-6])
def test_uniform_solver_repeats_with_other_densities(tol: float) -> None:
    solver, plain = _uniform(tol), _uniform(tol)
    plain._solver_calls.enabled = False
    rng = np.random.default_rng(5)
    f, g = rng.normal(size=(2, solver.n_dof))
    u_f, u_g = solver.solve(f), solver.solve(g)
    kept = u_f.copy()
    np.testing.assert_array_equal(solver.solve(f), kept)
    np.testing.assert_array_equal(u_f, kept)
    np.testing.assert_array_equal(plain.solve(f), u_f)
    np.testing.assert_array_equal(plain.solve(g), u_g)
    # A solve that fails on its input does not harm the next one.
    with pytest.raises(ValueError, match="non-finite"):
        solver.solve(np.full_like(f, np.inf), include_near=False)
    np.testing.assert_array_equal(solver.solve(g), u_g)


def test_parts_of_the_uniform_solver_return_their_own_arrays() -> None:
    solver = _uniform()
    f = np.random.default_rng(6).normal(size=solver.n_dof)
    for kw in ({"include_near": False}, {"include_far": False}):
        u_f = solver.solve(f, **kw)
        kept = u_f.copy()
        solver.solve(2.0 * f)
        np.testing.assert_array_equal(u_f, kept)
    mpoles = np.random.default_rng(7).normal(size=(8**3, (solver.order + 1) ** 2))
    leaf, *_ = solver._hierarchy.run_m2m_m2l_l2l(mpoles)
    kept = leaf.copy()
    solver._hierarchy.run_m2m_m2l_l2l(-mpoles)
    np.testing.assert_array_equal(leaf, kept)


def test_two_uniform_solvers_and_two_threads() -> None:
    low, high = _uniform(1.0e-3), _uniform(1.0e-6)
    fs = np.random.default_rng(8).normal(size=(4, low.n_dof))
    ref = {(s, i): s.solve(f) for s in (low, high) for i, f in enumerate(fs)}
    for (solver, i), u in ref.items():
        np.testing.assert_array_equal(solver.solve(fs[i]), u)

    # Both threads use the same solver, with different densities.
    bad: list[int] = []

    def work(start: int) -> None:
        for k in range(start, start + 12):
            i = k % len(fs)
            if not np.array_equal(low.solve(fs[i]), ref[low, i]):
                bad.append(i)

    threads = [threading.Thread(target=work, args=(k,)) for k in (0, 2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(300.0)
    assert not bad


def test_kept_arrays_go_with_the_uniform_solver() -> None:
    # Warm process-level compiled kernel caches before disabling cyclic GC:
    # cold Loopty/Loopy compilation can leave unreachable frame cycles that
    # hold the outer solve frame until the next cyclic collection.
    warm = _uniform()
    warm.solve(np.ones(warm.n_dof))
    del warm

    solver = _uniform()
    f = np.random.default_rng(9).normal(size=solver.n_dof)
    gc.collect()
    gc.disable()
    try:
        for _ in range(2):
            solver.solve(f)
        roots = [
            weakref.ref(ncb._root(arr))
            for arr in solver._solver_calls.scratch._bufs.values()
        ]
        mine = weakref.ref(f)
        del f
        assert mine() is None
        assert roots
        assert all(root() is not None for root in roots)
        del solver
        assert all(root() is None for root in roots)
    finally:
        gc.enable()


# }}}


# {{{ the adaptive engines


@lru_cache(maxsize=1)
def _queue() -> Any:
    cl = pytest.importorskip("pyopencl")
    try:
        from _opencl_test_utils import create_fp64_context_or_skip
    except ImportError:
        from test._opencl_test_utils import create_fp64_context_or_skip
    return cl.CommandQueue(create_fp64_context_or_skip())


@lru_cache(maxsize=4)
def _problem(dim: int, corner: float) -> tuple[Any, np.ndarray, np.ndarray]:
    """Return a plan on a tree refined around a corner, weights and a density."""
    from sumpy.array_context import PyOpenCLArrayContext

    from volumential.fmm.native_driver import build_native_fmm_plan
    from volumential.mesh import meshgen, tree as mesh_tree

    queue = _queue()
    make = meshgen.MeshGen2D if dim == 2 else meshgen.MeshGen3D
    mesh = make(3, 3, a=0.0, b=1.0, queue=queue)

    def mark(tree: Any) -> np.ndarray:
        x = np.asarray(tree.leaf_centers)
        x = x if x.shape[1] == dim else x.T
        near = np.max(np.abs(x - corner), axis=1)
        return near <= 0.5 ** (np.asarray(tree.leaf_levels) + 1)

    tree, _ = mesh_tree.adapt_boxtree(
        mesh.boxtree, mark, max_level=4 if dim == 3 else 5, max_passes=3
    )
    mesh.boxtree = tree
    mesh.quadrature = mesh_tree.QuadratureOnBoxTree(tree, mesh.quadrature_formula)
    pts = np.asarray(mesh.get_q_points())
    pts = pts if pts.shape[1] == dim else pts.T
    ptree = mesh_tree.build_particle_tree_from_box_tree(
        PyOpenCLArrayContext(queue), tree, pts
    )
    plan = build_native_fmm_plan(
        ptree, traversal_mode="implicit_morton", queue=queue
    )
    f = np.sin(5.0 * pts[:, 0] + 1.0) * np.cos(3.0 * pts[:, 1]) + 0.3
    return plan, np.asarray(mesh.get_q_weights()), f


#: Engine, dimension and options. Together they enter each kind of far field: with
#: and without a fast octant translation, real, complex, and with 16 bit storage.
ENGINES: dict[str, tuple[str, int, dict[str, Any]]] = {
    "exp": ("exp", 3, {"tol": 1e-6, "precision": "fp64"}),
    "exp-dense-stored": (
        "exp",
        3,
        {"tol": 1e-4, "m2m_mode": "dense_wh", "unequal_lists": "stored"},
    ),
    "exp-fp16": ("exp", 3, {"tol": 1e-4, "precision": "fp16_mixed"}),
    "taylor": ("taylor", 3, {"tol": 1e-6, "precision": "fp64"}),
    "taylor-fp16": ("taylor", 2, {"tol": 1e-4, "precision": "fp16_mixed"}),
    "taylor-monomial": ("taylor", 2, {"tol": 1e-6, "basis": "monomial"}),
    "taylor-svd": ("taylor", 2, {"tol": 1e-5, "m2l_mode": "svd"}),
    "taylor-complex": (
        "taylor",
        2,
        {
            "tol": 1e-6,
            "kernel_type": "helmholtz",
            "helmholtz_k": 4.0,
            "dtype": np.complex128,
        },
    ),
}


def _engine(
    name: str,
    corner: float = 0.3,
    *,
    keep: bool = True,
    plan_options: dict[str, Any] | None = None,
    **kw: Any,
) -> Any:
    import sumpy.kernel as sk

    from volumential.fmm.exp_m2l import make_exp_m2l_solver
    from volumential.fmm.native_driver import build_native_fmm_plan
    from volumential.fmm.taylor_m2l import make_taylor_m2l_solver

    kind, dim, options = ENGINES[name]
    options = {"backend": "loopty-c", **options, **kw}
    if kind == "taylor" and "kernel_type" not in options:
        options["kernel"] = sk.LaplaceKernel(dim)
    make = make_exp_m2l_solver if kind == "exp" else make_taylor_m2l_solver
    plan = _problem(dim, corner)[0]
    if plan_options:
        plan = build_native_fmm_plan(
            plan.traversal.tree, queue=_queue(), **plan_options
        )
    engine = make(_queue(), plan, quad_order=3, **options)
    engine._solver_calls.enabled &= keep
    return engine


def _far(engine: Any, w: np.ndarray, f: np.ndarray, **kw: Any) -> np.ndarray:
    from volumential.fmm.native_driver import to_host

    f = f.astype(engine.dtype)
    pot = engine.solve(w * f, f, exclude_list1=True, **kw)
    return np.asarray(to_host(_queue(), pot))


@pytest.fixture
def unbound(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Names of the kernels whose arguments were checked, also to bind a call."""
    names: list[str] = []
    once = ncb.NativeCKernel.call_once

    def noted(self: Any, *args: Any, **kwargs: Any) -> None:
        names.append(self.name)
        once(self, *args, **kwargs)

    monkeypatch.setattr(ncb.NativeCKernel, "call_once", noted)

    bind = ncb._bind_fixed

    def bound(kern: Any, kwargs: dict[str, Any]) -> Any:
        names.append(kern.name)
        return bind(kern, kwargs)

    monkeypatch.setattr(ncb, "_bind_fixed", bound)
    return names


@pytest.mark.parametrize("name", ENGINES)
def test_engines_keep_their_calls(name: str, unbound: list[str]) -> None:
    """The third solve checks nothing again, and all solves are the plain ones."""
    _, w, f = _problem(ENGINES[name][1], 0.3)
    g = f**2 - 0.4
    engine, plain = _engine(name), _engine(name, keep=False)
    # In tree order the potentials are not reordered, which would copy them.
    order = {"reorder_sources": False, "reorder_potentials": False}
    u_f = _far(engine, w, f, **order)
    kept = u_f.copy()
    _far(engine, w, f + g, **order)
    n_calls = len(engine._solver_calls._calls)
    unbound.clear()
    u_g = _far(engine, w, g, **order)
    assert unbound == []
    assert len(engine._solver_calls._calls) == n_calls
    np.testing.assert_array_equal(u_f, kept)
    np.testing.assert_array_equal(_far(plain, w, f, **order), u_f)
    np.testing.assert_array_equal(_far(plain, w, g, **order), u_g)
    assert unbound
    np.testing.assert_array_equal(_far(engine, w, f), _far(plain, w, f))


@pytest.mark.parametrize("name", ["exp", "taylor-complex"])
def test_stage_results_belong_to_the_caller(name: str) -> None:
    """A stage called on its own returns arrays that no later solve writes to."""
    _, w, f = _problem(ENGINES[name][1], 0.3)
    engine = _engine(name)
    _far(engine, w, f)
    tree = engine.traversal
    weights = np.empty(1, dtype=object)
    weights[0] = (w * f).astype(engine.dtype)
    mpoles, _ = engine.form_multipoles(
        tree.level_start_source_box_nrs, tree.source_boxes, weights
    )
    parts = [lv.re if hasattr(lv, "re") else lv for lv in mpoles]
    before = [arr.copy() for arr in parts]
    assert any(arr.any() for arr in before)
    _far(engine, w, 1.0 - f)
    for arr, ref in zip(parts, before, strict=True):
        np.testing.assert_array_equal(arr, ref)


def test_another_tree_and_two_engines_in_turn() -> None:
    engines = {c: (_engine("taylor", c), *_problem(3, c)[1:]) for c in (0.3, 0.8)}
    ref = {c: _far(*case) for c, case in engines.items()}
    for _ in range(2):
        for c, case in engines.items():
            np.testing.assert_array_equal(_far(*case), ref[c])


@pytest.mark.parametrize("name", ["taylor-monomial", "taylor-fp16", "taylor"])
def test_batches_keep_their_calls(name: str, unbound: list[str]) -> None:
    """A batch checks only the calls that read or write arrays of the caller."""
    _, w, f = _problem(ENGINES[name][1], 0.3)
    fs = np.stack([f, f**2 - 0.4, np.cos(f)])
    engine, plain = _engine(name), _engine(name, keep=False)

    def solve(eng: Any, x: np.ndarray) -> np.ndarray:
        return eng.solve_batch(w * x, x, exclude_list1=True)

    first = solve(engine, fs)
    kept = first.copy()
    solve(engine, 1.0 - fs)
    n_calls = len(engine._solver_calls._calls)
    unbound.clear()
    second = solve(engine, fs[::-1])
    assert len(unbound) <= 3
    assert all("pack" in kernel for kernel in unbound)
    assert len(engine._solver_calls._calls) == n_calls
    np.testing.assert_array_equal(first, kept)
    np.testing.assert_array_equal(solve(plain, fs), first)
    np.testing.assert_array_equal(solve(plain, fs[::-1]), second)
    # One column in between uses other arrays.
    np.testing.assert_array_equal(_far(engine, w, f), _far(plain, w, f))
    np.testing.assert_array_equal(solve(engine, fs), first)


@pytest.fixture(scope="module")
def laplace_table(tmp_path_factory: pytest.TempPathFactory) -> Any:
    from volumential.tables.cache import NearFieldInteractionTableManager

    path = tmp_path_factory.mktemp("tables") / "bound_calls.sqlite"
    with NearFieldInteractionTableManager(
        str(path), root_extent=1.0, queue=_queue()
    ) as manager:
        return manager.get_table(3, "Laplace", 3, queue=_queue())[0]


@pytest.mark.parametrize(
    ("kind", "pde_conforming", "precision"),
    [
        ("exp", "auto", "fp64"),
        ("exp", False, "fp64"),
        ("taylor", "auto", "fp32"),
        ("taylor", False, "fp64"),
    ],
)
def test_the_near_field_keeps_its_calls(
    kind: str,
    pde_conforming: Any,
    precision: str,
    laplace_table: Any,
    unbound: list[str],
) -> None:
    """With List 1 the fourth solve checks nothing again."""
    _, w, f = _problem(3, 0.3)
    options = {
        "near_field_table": laplace_table,
        "pde_conforming": pde_conforming,
        "precision": precision,
        "tol": 1e-4,
    }
    engine, plain = _engine(kind, **options), _engine(kind, keep=False, **options)

    def solve(eng: Any, x: np.ndarray) -> np.ndarray:
        x = x.astype(eng.dtype)
        order = {"reorder_sources": False, "reorder_potentials": False}
        return np.asarray(eng.solve(w * x, x, **order))

    for x in (f, f + 1.0):
        solve(engine, x)
    first = solve(engine, f)
    kept = first.copy()
    n_calls = len(engine._solver_calls._calls)
    unbound.clear()
    second = solve(engine, 2.0 - f)
    # The near field has its own bound calls and clears its array by a plain one.
    assert set(unbound) <= {"zero_u64_kernel"}
    assert len(engine._solver_calls._calls) == n_calls
    np.testing.assert_array_equal(first, kept)
    np.testing.assert_array_equal(solve(plain, f), first)
    np.testing.assert_array_equal(solve(plain, 2.0 - f), second)


#: Solves that keep nothing: the engine, options of the plan and of the solve.
PLAIN_ROUTES: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {
    "exp-list1": ("exp", {}, {"list1_only": True}),
    "exp-csr": ("exp", {"traversal_mode": "explicit_csr"}, {}),
    "exp-streamed": ("exp", {"out_of_core": True}, {}),
    "taylor-list1": ("taylor", {}, {"list1_only": True}),
    "taylor-streamed": ("taylor", {"out_of_core": True}, {}),
}


@pytest.mark.parametrize("route", PLAIN_ROUTES)
def test_two_threads_in_solves_that_keep_nothing(
    route: str, laplace_table: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One thread takes the route, the other one the usual solve if there is one."""
    from volumential.fmm.native_driver import to_host

    kind, plan_options, solve_options = PLAIN_ROUTES[route]
    _, w, f = _problem(3, 0.3)
    engine = _engine(
        kind, near_field_table=laplace_table, plan_options=plan_options, tol=1e-4
    )
    mode = engine.native_plan.resolved_mode
    assert mode == plan_options.get("traversal_mode", "implicit_morton")

    def solve(x: np.ndarray, **kw: Any) -> np.ndarray:
        return np.array(to_host(_queue(), engine.solve(w * x, x, **kw)))

    jobs = [(f, solve_options), (f**2 - 0.4, {})]
    refs = [solve(x, **kw) for x, kw in jobs]
    wrong: list[Any] = []

    def work(i: int) -> None:
        x, kw = jobs[i]
        for _ in range(8):
            try:
                if not np.array_equal(solve(x, **kw), refs[i]):
                    wrong.append(i)
            except Exception as exc:
                wrong.append((i, exc))

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    try:
        threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(300.0)
    finally:
        sys.setswitchinterval(interval)
    assert not wrong

    # The race above may be won by chance, so look at the lock as well.
    free: list[bool] = []
    validate = engine.validate_source_fields

    def spy(*args: Any, **kwargs: Any) -> Any:
        free.append(_is_free(engine._solver_calls))
        return validate(*args, **kwargs)

    monkeypatch.setattr(engine, "validate_source_fields", spy)
    solve(f, **solve_options)
    assert free
    assert not any(free)
    assert _is_free(engine._solver_calls)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_check_of_the_weights_sees_every_node(dtype: type) -> None:
    """The near field uses the encoded far-field sources only if they fit."""
    from volumential.fmm.pde_conforming._native_c import (
        run_verify_canonical_weights_native_c as verify,
    )

    rng = np.random.default_rng(3)
    n_box, n_q = 5, 27
    nodes = rng.permutation(n_box * n_q).astype(np.int32).reshape(n_box, n_q)
    inv_w, inv_vol = 1.0 + rng.random(n_q), 1.0 + rng.random(n_box)
    f = rng.standard_normal(n_box * n_q).astype(dtype)
    w = np.empty_like(f)
    w[nodes] = f[nodes] / (inv_vol[:, None] * inv_w)
    diff, ref = verify(w, f, nodes, inv_w, inv_vol)
    assert ref == np.max(np.abs(f))
    assert diff <= 8 * np.finfo(dtype).eps * ref
    for at in (0, n_box * n_q - 1):
        for arr in (w, f):
            old = arr[at]
            arr[at] = old + 1.0
            assert verify(w, f, nodes, inv_w, inv_vol)[0] > 0.1
            arr[at] = np.nan
            assert np.isnan(verify(w, f, nodes, inv_w, inv_vol)[0])
            arr[at] = old


def test_opencl_engines_keep_nothing() -> None:
    _, w, f = _problem(2, 0.3)
    engine = _engine("taylor-monomial", backend="opencl")
    ref = _far(engine, w, f)
    np.testing.assert_array_equal(_far(engine, w, f), ref)
    assert not engine._solver_calls.enabled
    assert not engine._solver_calls._calls


# }}}
