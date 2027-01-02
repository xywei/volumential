# SPDX-License-Identifier: MIT
"""The choice of the near-field method: registry, selection, manager, solvers."""

from __future__ import annotations

import gc
import itertools
import types
from typing import Any, get_args

import numpy as np
import pytest

import pyopencl.array as cla
import sumpy.kernel as sk

from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.precision import PrecisionPolicy
from volumential.fmm import list1_fold as lf, near_field_manager as nfm
from volumential.fmm.driver import drive_volume_fmm, make_volume_fmm_wrangler
from volumential.fmm.fast_native_fmm import (
    FastNativeVolumeFMM,
    FastNativeVolumeFMMConfig,
    clear_fast_native_volume_table_cache,
)
from volumential.fmm.near_field_manager import NearFieldManager
from volumential.fmm.near_field_selection import (
    NEAR_FIELD_REGISTRY,
    NearFieldMethod,
    NearFieldUnsupportedError,
    estimate_near_field_memory,
    format_near_field_table,
    select_near_field_method,
)
from volumential.fmm.pde_conforming import PDEConformingConfig
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info


needs_c = pytest.mark.skipif(
    not native_c_available(), reason="the uniform solver needs a C99 compiler"
)

UNIFORM = ("folded_pde", "pde", "folded_svd", "svd", "sog")
FULL = pytest.mark.full_accuracy


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# {{{ registry and selection


def test_registry_has_one_entry_per_method() -> None:
    import importlib

    assert set(NEAR_FIELD_REGISTRY) == set(get_args(NearFieldMethod))
    for name, spec in NEAR_FIELD_REGISTRY.items():
        assert spec.name == name
        assert hasattr(importlib.import_module(spec.module), spec.entry_point)
        solvers = [cap.solver for cap in spec.capabilities]
        assert solvers and len(solvers) == len(set(solvers))
        assert f"`{name}`" in format_near_field_table()
    sog = NEAR_FIELD_REGISTRY["sog"]
    assert any(cap.adaptive for cap in sog.capabilities)


@needs_c
@pytest.mark.parametrize(
    ("kwargs", "method"),
    [
        ({"quad_order": 8}, "folded_pde"),
        ({"quad_order": 8, "density": "any"}, "folded_svd"),
        ({"quad_order": 2}, "pde"),
        ({"quad_order": 2, "density": "any"}, "svd"),
        ({"quad_order": 8, "n_boxes": 1}, "pde"),
        ({"quad_order": 8, "adaptive": True}, "folded_pde"),
        ({"quad_order": 8, "adaptive": True, "execution": "opencl"}, "pde"),
        ({"quad_order": 8, "adaptive": True, "dtype": "fp16"}, "pde"),
        ({"quad_order": 8, "target": "gpu"}, "pde"),
        ({"quad_order": 3, "target": "gpu"}, "plain"),
        ({"quad_order": 8, "adaptive": True, "density": "any"}, "plain"),
        ({"quad_order": 4, "kernel": "helmholtz"}, "folded_pde"),
        ({"quad_order": 3, "dim": 2}, "pde"),
        ({"quad_order": 2, "dim": 2}, "plain"),
        ({"quad_order": 6, "dim": 1}, "plain"),
        ({"quad_order": 6, "kernel": "custom"}, "plain"),
        ({"quad_order": 6, "kernel": "custom", "dtype": "fp16"}, "plain"),
        (
            {"quad_order": 6, "adaptive": True, "density": "any", "dtype": "fp16"},
            "plain",
        ),
        ({"quad_order": 1}, "plain"),
        ({"quad_order": 1, "solver": "wrangler", "execution": "c"}, "plain"),
    ],
)
def test_automatic_choice(kwargs, method) -> None:
    choice = select_near_field_method(**kwargs)
    assert choice.method == method
    assert choice.requested == "auto"
    assert repr(method) in choice.rationale
    assert choice.config_hints["near_field"] == method
    # Every other method is listed with a reason.
    others = {alt.method for alt in choice.alternatives}
    assert others == set(NEAR_FIELD_REGISTRY) - {method}
    assert all(alt.reason for alt in choice.alternatives)
    # What the choice calls supported can be asked for by name.
    for name in choice.supported_methods:
        again = select_near_field_method(near_field=name, **kwargs)
        assert (again.method, again.requested) == (name, name)
    for name in set(NEAR_FIELD_REGISTRY) - set(choice.supported_methods):
        with pytest.raises(NearFieldUnsupportedError, match="Supported here"):
            select_near_field_method(near_field=name, **kwargs)


@needs_c
def test_refusals_name_the_reason_and_what_works() -> None:
    with pytest.raises(NearFieldUnsupportedError, match="adaptive"):
        select_near_field_method(
            quad_order=6, adaptive=True, solver="uniform", near_field="sog"
        )
    with pytest.raises(NearFieldUnsupportedError, match="opencl") as info:
        select_near_field_method(
            quad_order=6,
            adaptive=True,
            solver="wrangler",
            execution="opencl",
            near_field="sog",
        )
    assert "'plain'" in str(info.value) and "'pde'" in str(info.value)
    assert (
        select_near_field_method(
            quad_order=6,
            adaptive=True,
            solver="wrangler",
            execution="c",
            near_field="sog",
        ).method
        == "sog"
    )
    with pytest.raises(NearFieldUnsupportedError, match="resolved density"):
        select_near_field_method(quad_order=6, density="any", near_field="pde")
    with pytest.raises(NearFieldUnsupportedError, match="only the wranglers"):
        select_near_field_method(quad_order=6, solver="uniform", near_field="plain")
    with pytest.raises(NearFieldUnsupportedError, match="helmholtz"):
        select_near_field_method("helmholtz", quad_order=6, solver="uniform")
    # The PDE-conforming tables start at order 2.
    lowest = select_near_field_method(quad_order=1, solver="wrangler")
    assert lowest.supported_methods == ("plain",)
    for method in ("pde", "folded_pde"):
        with pytest.raises(NearFieldUnsupportedError, match="order 2 or more"):
            select_near_field_method(
                quad_order=1, solver="wrangler", near_field=method
            )


@needs_c
@pytest.mark.parametrize("near_field", ["auto", *UNIFORM])
def test_uniform_solver_has_no_opencl(near_field) -> None:
    kw = {"quad_order": 6, "solver": "uniform", "near_field": near_field}
    with pytest.raises(NearFieldUnsupportedError, match="execution='c'"):
        select_near_field_method(execution="opencl", **kw)
    assert select_near_field_method(execution="c", **kw).execution == "c"


@pytest.mark.parametrize(
    "bad",
    [
        {"near_field": "fast"},
        {"density": "smooth"},
        {"quad_order": 0},
        {"quad_order": 4.7},
        {"quad_order": 1, "solver": "uniform"},
        {"dim": 4},
        {"tol": 0.0},
        {"dtype": "float64"},
        {"execution": "cuda"},
        {"target": "gpu", "execution": "c"},
        {"solver": "sumpy"},
        {"max_memory_bytes": 0},
        {"max_memory_bytes": 10**9, "adaptive": True},
    ],
)
def test_wrong_arguments_raise(bad) -> None:
    with pytest.raises(ValueError):
        select_near_field_method(**{"quad_order": 6, **bad})


def test_kernel_objects() -> None:
    class Foreign:
        dim = 3

        def get_base_kernel(self):
            return self

    def family(kernel):
        return select_near_field_method(
            kernel, quad_order=6, solver="wrangler"
        ).kernel_family

    assert family(sk.AxisTargetDerivative(0, sk.LaplaceKernel(3))) == "laplace"
    assert family(sk.ElasticityKernel(3, 0, 1)) == "navier"
    assert family(sk.StokesletKernel(3, 0, 1)) == "stokes"
    # Unknown kernel objects are served by the full table.
    assert family(Foreign()) == "custom"
    for bad in ("nonsense", object()):
        with pytest.raises(ValueError):
            family(bad)


@needs_c
def test_memory_limit() -> None:
    kw = {"quad_order": 8, "n_boxes": 512, "density": "any"}
    free = select_near_field_method(**kw)
    assert free.method == "folded_svd"
    sizes = {
        m: estimate_near_field_memory(m, quad_order=8, n_boxes=512).total_bytes
        for m in UNIFORM
    }
    assert min(sizes, key=lambda m: sizes[m]) == "sog"
    tight = select_near_field_method(**kw, max_memory_bytes=sizes["sog"])
    assert tight.method == "sog"
    assert "limit" in tight.rationale
    with pytest.raises(NearFieldUnsupportedError, match="limit"):
        select_near_field_method(
            **kw, max_memory_bytes=sizes["sog"], near_field="folded_svd"
        )
    with pytest.raises(NearFieldUnsupportedError, match="no near-field method"):
        select_near_field_method(**kw, max_memory_bytes=1000)
    unlimited = select_near_field_method(**kw, max_memory_bytes=float("inf"))
    assert unlimited.method == free.method


def test_no_compiler_rules_the_fold_out(monkeypatch) -> None:
    monkeypatch.setattr(lf, "native_c_available", lambda: False)
    choice = select_near_field_method(quad_order=8, solver="uniform")
    assert choice.method == "pde"
    with pytest.raises(NearFieldUnsupportedError, match="compiler"):
        select_near_field_method(
            quad_order=8, solver="uniform", near_field="folded_svd"
        )


# }}}


# {{{ the manager


@needs_c
def test_manager_builds_only_what_is_asked_for(monkeypatch) -> None:
    built: list[str] = []
    for name in ("build_list1_factored_table", "build_list1_sog_table"):
        orig = getattr(nfm, name)

        def counted(config, _orig=orig):
            built.append(getattr(config, "factoring_mode", "sog"))
            return _orig(config)

        monkeypatch.setattr(nfm, name, counted)
    clear_fast_native_volume_table_cache()
    man = NearFieldManager(4, box_extent=0.25, tol=1e-6)
    assert built == []
    assert not man.is_built("pde") and man.memory_bytes("pde") is None
    pde = man.get("pde")
    assert built == ["pde_conforming"]
    assert not pde.from_cache and pde.build_s > 0 and pde.scale == 0.25**2
    # The folded method uses the same table.
    assert man.get("folded_pde") is pde
    man.get("sog")
    assert built == ["pde_conforming", "sog"]
    assert not man.is_built("svd")
    # Another box size of the Laplace kernel shares the table.
    other = NearFieldManager(4, box_extent=0.5).get("pde")
    assert other.table is pde.table and other.from_cache and other.scale == 0.25
    assert other.build_s == pde.build_s
    assert built == ["pde_conforming", "sog"]
    # A tolerance has its own sum of Gaussians, a Yukawa box size its own table.
    NearFieldManager(4, box_extent=0.25, tol=1e-9).get("sog")
    # Tolerances that agree to three digits are still different ones.
    for tol in (1.001e-9, 9.999e-10):
        near = NearFieldManager(4, box_extent=0.25, tol=tol).get("sog")
        assert not near.from_cache and near.table.config.tol == tol
    assert built[2:] == ["sog"] * 3
    for extent in (0.25, 0.5):
        NearFieldManager(4, kernel="yukawa", kappa=2.0, box_extent=extent).get("svd")
    assert built[5:] == ["exact_orbit", "exact_orbit"]
    NearFieldManager(4, box_extent=0.25, use_cache=False).get("pde")
    assert built[-1] == "pde_conforming" and len(built) == 8
    clear_fast_native_volume_table_cache()
    NearFieldManager(4, box_extent=0.25).get("pde")
    assert len(built) == 9
    with pytest.raises(NearFieldUnsupportedError, match="plain"):
        man.get("plain")


# }}}


# {{{ the uniform solver


@needs_c
@pytest.mark.parametrize(
    ("kernel", "kappa", "q"),
    [("laplace", 0.0, 4), ("laplace", 0.0, 6), ("yukawa", 3.0, 5)],
)
def test_uniform_solver_methods_agree(kernel, kappa, q) -> None:
    """All methods give the same potential of a resolved density."""
    kw = {
        "level": 2,
        "quad_order": q,
        "domain": (0.0, 1.0),
        "kernel": kernel,
        "kappa": kappa,
        "tol": 1e-9,
    }
    pot = {}
    for method in UNIFORM:
        solver = FastNativeVolumeFMM(near_field=method, **kw)
        assert solver.near_field_choice.method == method
        # Only its own table exists.
        assert solver.near_field_manager.is_built(method)
        assert len(solver.near_field_manager._tables) == 1
        pts = solver.grid_points()
        # Resolved: a polynomial of low degree that vanishes at the boundary.
        f = np.prod(pts * (1.0 - pts), axis=-1)
        g = np.random.default_rng(1).standard_normal(f.shape)
        pot[method] = solver.solve(f), solver.solve(g, include_far=False)
        rep = solver.near_field_report()
        assert rep.method == rep.requested == method
        assert rep.built and rep.table_bytes > 0 and rep.build_s > 0
        if NEAR_FIELD_REGISTRY[method].folded:
            assert rep.work_bytes > 0
    for method in UNIFORM:
        assert _rel(pot[method][0], pot["svd"][0]) < (3e-5 if q == 4 else 2e-6)
        # Noise separates the methods that take any density from the others.
        err = _rel(pot[method][1], pot["svd"][1])
        if NEAR_FIELD_REGISTRY[method].needs_resolved_density:
            assert err > 1e-3
        else:
            assert err < 1e-9


@needs_c
@pytest.mark.parametrize("tol", [1e-6, 1e-10])
def test_sog_solver_against_exact_solution(tol) -> None:
    """The whole solve with the sum of Gaussians, against an exact potential."""
    a = 160.0
    solver = FastNativeVolumeFMM(
        level=3, quad_order=8, domain=(-0.5, 0.5), tol=tol, near_field="sog"
    )
    r2 = np.sum(solver.grid_points() ** 2, axis=-1)
    u = np.exp(-a * r2)
    pot = solver.solve((6.0 * a - 4.0 * a * a * r2) * u)
    ref = FastNativeVolumeFMM(
        level=3, quad_order=8, domain=(-0.5, 0.5), tol=tol, near_field="svd"
    ).solve((6.0 * a - 4.0 * a * a * r2) * u)
    assert _rel(pot, u) < 1e-4
    assert _rel(pot, ref) < 10 * tol


@needs_c
def test_uniform_solver_default_and_density() -> None:
    kw = {"level": 2, "quad_order": 6}
    solver = FastNativeVolumeFMM(**kw)
    assert solver.near_field_choice.method == "folded_pde"
    assert solver.factoring_mode == "pde_conforming"
    solver = FastNativeVolumeFMM(FastNativeVolumeFMMConfig(density="any", **kw))
    assert solver.near_field_choice.method == "folded_svd"
    assert solver.factoring_mode == "exact_orbit"
    solver = FastNativeVolumeFMM(density="any", near_field_max_bytes=2 * 10**6, **kw)
    assert solver.near_field_choice.method == "sog"
    assert solver.factoring_mode is None and solver.list1_table is None
    text = str(solver.near_field_report())
    assert "limit" in text and "not 'pde'" in text
    with pytest.raises(NearFieldUnsupportedError, match="Supported here"):
        FastNativeVolumeFMM(near_field="plain", **kw)
    with pytest.raises(NearFieldUnsupportedError, match="resolved"):
        FastNativeVolumeFMM(near_field="folded_pde", density="any", **kw)


@needs_c
def test_older_options_still_decide() -> None:
    kw = {"level": 2, "quad_order": 6}
    for mode, fold, method in (
        ("exact_orbit", None, "folded_svd"),
        ("exact_orbit", False, "svd"),
        ("pde_conforming", False, "pde"),
        (None, False, "pde"),
        (None, True, "folded_pde"),
    ):
        solver = FastNativeVolumeFMM(factoring_mode=mode, list1_fold=fold, **kw)
        assert solver.near_field_choice.method == method
        assert "was given" in solver.near_field_choice.rationale
        # Naming the method that they describe is no contradiction.
        FastNativeVolumeFMM(
            factoring_mode=mode, list1_fold=fold, near_field=method, **kw
        )
    for bad in (
        {"near_field": "sog", "factoring_mode": "exact_orbit"},
        {"near_field": "pde", "factoring_mode": "exact_orbit"},
        {"near_field": "folded_pde", "list1_fold": False},
        {"near_field": "sog", "list1_fold": True},
    ):
        with pytest.raises(ValueError, match="contradicts"):
            FastNativeVolumeFMM(**kw, **bad)


@needs_c
def test_configuration_of_a_solver_can_be_changed(monkeypatch) -> None:
    """``solver.config`` keeps what the caller gave, not what was chosen."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    kw = {"level": 2, "quad_order": 6}

    def method(config, **changes):
        return FastNativeVolumeFMM(config, **changes).near_field_choice.method

    default = FastNativeVolumeFMM(**kw)
    again = FastNativeVolumeFMM(default.config)
    assert again.config == default.config
    assert again.near_field_choice == default.near_field_choice
    for name in UNIFORM:
        assert method(default.config, near_field=name) == name
        named = FastNativeVolumeFMM(near_field=name, **kw)
        assert method(named.config) == name
        assert method(named.config, near_field="auto") == "folded_pde"
    assert method(default.config, density="any") == "folded_svd"

    # A memory limit chooses among all methods, not only those of the old table.
    small = estimate_near_field_memory("pde", quad_order=6, n_boxes=64).total_bytes
    limited = FastNativeVolumeFMM(near_field_max_bytes=small, **kw)
    assert limited.near_field_choice.method == "pde"
    assert method(limited.config) == "pde"
    any_density = FastNativeVolumeFMM(density="any", **kw).config
    assert method(any_density, near_field_max_bytes=2 * 10**6) == "sog"

    # An older option that the caller gave is kept.
    given = FastNativeVolumeFMM(factoring_mode="exact_orbit", **kw).config
    assert method(given) == "folded_svd"
    with pytest.raises(ValueError, match="contradicts"):
        FastNativeVolumeFMM(given, near_field="sog")


def _array_bytes(*roots: Any) -> int:
    """Bytes of all arrays reachable from *roots*, by the garbage collector.

    This shares no code with the report and knows nothing about the classes.
    """
    seen: set[int] = set()
    owners: dict[int, int] = {}
    stack = list(roots)
    while stack:
        obj = stack.pop()
        if isinstance(obj, (type, types.ModuleType)) or id(obj) in seen:
            continue
        # Compiled kernels are shared by everything in the process.
        if type(obj).__name__ == "NativeCKernel":
            continue
        seen.add(id(obj))
        if isinstance(obj, np.ndarray):
            while isinstance(obj.base, np.ndarray):
                obj = obj.base
            owners[id(obj)] = obj.nbytes
        elif not (isinstance(obj, dict) and "__spec__" in obj):
            stack.extend(gc.get_referents(obj))
    return sum(owners.values())


def _near_field_bytes(solver: FastNativeVolumeFMM) -> int:
    """Bytes that *solver* really holds for the near field."""
    if solver.sog_table is not None:
        # The two arrays of an apply are gone by now.
        return _array_bytes(solver.sog_table) + 16 * solver.n_dof
    names = [
        name
        for name in vars(solver)
        if name.startswith(("_src_", "_tgt_", "_node_", "_oct_", "_l1_"))
    ]
    assert len(names) == 8
    return _array_bytes(solver.list1_table, [getattr(solver, n) for n in names])


@needs_c
@pytest.mark.parametrize(
    "q",
    [
        2,
        pytest.param(3, marks=FULL),
        4,
        5,
        pytest.param(6, marks=FULL),
        7,
        8,
        pytest.param(9, marks=FULL),
        pytest.param(10, marks=FULL),
        pytest.param(11, marks=FULL),
        12,
    ],
)
def test_memory_estimates(q, monkeypatch) -> None:
    """The report is the memory in use, and the estimate bounds it closely."""
    kernels = [("laplace", 0.0)] + [("yukawa", 5.0)] * (q in (5, 8))
    levels = (1, 2) if q >= 11 else ((1, 2, 3, 4) if q in (4, 7) else (1, 2, 3))
    for (kernel, kappa), level, threads, method in itertools.product(
        kernels, levels, (1, 4), UNIFORM
    ):
        monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
        n = 2**level
        solver = FastNativeVolumeFMM(
            level=level,
            quad_order=q,
            kernel=kernel,
            kappa=kappa,
            domain=(0.0, n),
            near_field=method,
        )
        if solver.list1_table is not None:
            # The report counts the folds of all grids that share the table.
            solver.list1_table._grid_folds.clear()
        solver.solve(np.ones((n, n, n, q**3)), include_far=False)
        rep = solver.near_field_report()
        est = estimate_near_field_memory(
            method,
            quad_order=q,
            n_boxes=n**3,
            tol=solver.config.tol,
            n_threads=threads,
        )
        case = f"{method}, {n**3} boxes, {threads} threads"
        used = rep.table_bytes + rep.work_bytes
        assert used == _near_field_bytes(solver), case
        assert rep.table_bytes <= est.table_bytes, case
        assert used <= est.total_bytes, case
        assert est.total_bytes <= 1.6 * used + 1e5, case
        del solver
    gc.collect()


@needs_c
@pytest.mark.parametrize(
    ("q", "level", "limit"), [(7, 3, 18e6), (8, 3, 25e6), (8, 3, 50e6), (4, 4, 18e6)]
)
@pytest.mark.parametrize("density", ["resolved", "any"])
def test_memory_limit_is_kept(q, level, limit, density, monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    n = 2**level
    solver = FastNativeVolumeFMM(
        level=level, quad_order=q, density=density, near_field_max_bytes=limit
    )
    if solver.list1_table is not None:
        # Clear folds cached for other grid sizes so only this grid is counted.
        solver.list1_table._grid_folds.clear()
    solver.solve(np.ones((n, n, n, q**3)), include_far=False)
    rep = solver.near_field_report()
    assert rep.table_bytes + rep.work_bytes <= limit


@needs_c
def test_memory_limit_counts_the_whole_table() -> None:
    """A table keeps no dense operator of its build next to its factors."""
    clear_fast_native_volume_table_cache()
    # At q=12 (harm_deg=24) the factored table estimates ~26.7 MB, whereas
    # retaining any dense q^3 x q^3 operator adds ~24 MB (~50 MB total).
    q, limit = 12, 28_000_000
    solver = FastNativeVolumeFMM(
        level=1, quad_order=q, near_field="pde", near_field_max_bytes=limit
    )
    solver.solve(np.ones((2, 2, 2, q**3)), include_far=False)
    assert _near_field_bytes(solver) <= limit


# }}}


# {{{ the wranglers


def _tree(queue, q, level=2):
    mesh = MeshGen3D(q, level, -0.5, 0.5, queue=queue)
    return build_geometry_info(queue.context, queue, 3, q, mesh, a=-0.5, b=0.5)


@pytest.fixture(scope="module")
def _q4_tree(fp64_queue):
    return _tree(fp64_queue, 4)


@pytest.fixture(scope="module")
def small_problem(fp64_queue, shared_table_cache, _q4_tree):
    q = 4
    pts, wts, _tree_obj, trav = _q4_tree
    pts = np.stack([p.get(fp64_queue) for p in pts])
    f = cla.to_device(fp64_queue, np.exp(-60.0 * np.sum(pts**2, axis=0)))
    table = shared_table_cache(3, "Laplace", q, queue=fp64_queue)

    def make(**kwargs):
        return make_volume_fmm_wrangler(
            fp64_queue, trav, sk.LaplaceKernel(3), table, q, fmm_order=6, **kwargs
        )

    def solve(wrangler):
        out = drive_volume_fmm(trav, wrangler, f * wts, f)
        return out[0].get(fp64_queue)

    return make, solve


def test_wrangler_methods(small_problem) -> None:
    make, solve = small_problem
    default = make()
    rep = default.near_field_report()
    assert (rep.method, rep.requested, rep.built) == ("pde", "auto", False)
    pot = {"auto": solve(default)}
    rep = default.near_field_report()
    assert rep.method == "pde" and rep.built
    assert rep.table_bytes > 0 and rep.build_s > 0
    for method in ("pde", "folded_pde", "plain"):
        wrangler = make(near_field=method)
        assert wrangler.near_field_choice.method == method
        pot[method] = solve(wrangler)
        rep = wrangler.near_field_report()
        assert rep.method == rep.requested == method
        assert "asked for" in rep.rationale
        assert rep.table_bytes > 0
        assert (rep.work_bytes > 0) is (method == "folded_pde")
    # The default is what it was.
    assert np.array_equal(pot["auto"], pot["pde"])
    assert _rel(pot["folded_pde"], pot["pde"]) < 1e-12
    assert 0.0 < _rel(pot["pde"], pot["plain"]) < 1e-2


@needs_c
def test_wrangler_report_with_compiled_c(small_problem) -> None:
    make, solve = small_problem
    cfg = PDEConformingConfig(backend="loopty-c")
    wrangler = make(pde_conforming=cfg)
    solve(wrangler)
    assert wrangler.near_field_report().method == "folded_pde"
    wrangler = make(pde_conforming=cfg, near_field="pde")
    solve(wrangler)
    assert wrangler.near_field_report().method == "pde"
    assert wrangler.pde_conforming.effective_backend == "loopty-c"


def test_wrangler_any_density_and_refusals(small_problem) -> None:
    make, _ = small_problem
    wrangler = make(density="any")
    assert wrangler.near_field_choice.method == "plain"
    assert wrangler.near_field_report().method == "plain"
    assert wrangler._pde_conforming_engine is None
    for method in ("sog", "svd", "folded_svd"):
        with pytest.raises(NearFieldUnsupportedError, match="Supported here"):
            make(near_field=method)
    with pytest.raises(NearFieldUnsupportedError, match="resolved"):
        make(near_field="pde", density="any")
    for bad in (
        {"near_field": "pde", "pde_conforming": False},
        {"near_field": "plain", "pde_conforming": True},
        {"near_field": "pde", "pde_conforming": {"list1_fold": True}},
    ):
        with pytest.raises(ValueError):
            make(**bad)
    with pytest.raises(ValueError, match="near_field"):
        make(near_field="best")


def test_default_calls_never_raise_in_the_choice(small_problem) -> None:
    """Describing the default must not refuse what the wranglers accept."""
    make, solve = small_problem
    ref = solve(make(near_field="plain"))
    for kwargs, method in (
        ({"precision_tol": 1.0}, "pde"),
        ({"precision_tol": 2.0}, "pde"),
        ({"precision": "fp16"}, "pde"),
        ({"precision": "fp16", "density": "any"}, "plain"),
        ({"precision": "fp16", "near_field": "plain"}, "plain"),
    ):
        wrangler = make(**kwargs)
        assert wrangler.near_field_choice.method == method, kwargs
        pot = solve(wrangler)
        assert wrangler.near_field_report().method == method, kwargs
        if method == "plain":
            # The plain tables have no fp16 form; the rest works in fp32.
            assert _rel(pot, ref) < 1e-5


@pytest.mark.parametrize(
    "given", ["auto", True, {}, {"precision": "fp64"}, "config"]
)
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"precision_policy": PrecisionPolicy()},
        {"precision_tol": 1e-4},
        {"precision_tol": 1e-12},
        {"precision": "fp64", "precision_policy": PrecisionPolicy()},
        {"precision": "fp32"},
    ],
)
def test_named_method_keeps_the_precision(small_problem, given, options) -> None:
    """Naming a method changes neither the precision nor the number type."""
    make, _ = small_problem
    if given == "config":
        given = PDEConformingConfig()

    def state(wrangler):
        conf = wrangler.pde_conforming
        return (
            wrangler.dtype,
            conf.precision,
            conf.precision_tol,
            conf.precision_policy,
        )

    ref = state(make(pde_conforming=given, **options))
    if given == "auto" and set(options) == {"precision_policy"}:
        assert ref[:2] == (np.float32, "auto")
    for method in ("pde", "folded_pde"):
        named = make(pde_conforming=given, near_field=method, **options)
        assert state(named) == ref
        assert named.near_field_choice.method == method


@pytest.mark.parametrize("allow_fallback", [True, False])
def test_explicit_fold_never_falls_back(
    small_problem, monkeypatch, allow_fallback
) -> None:
    """``list1_fold=True`` raises with either value of ``allow_fallback``."""
    from volumential.fmm.pde_conforming import engine as eng

    make, solve = small_problem
    config = PDEConformingConfig(list1_fold=True, allow_fallback=allow_fallback)
    error = (
        lf.List1FoldUnsupportedError if allow_fallback else NearFieldUnsupportedError
    )
    with monkeypatch.context() as patch:
        patch.setattr(eng, "_MAX_NODE_LEBESGUE", 1e-3)
        with pytest.raises(error, match="Lebesgue"):
            solve(make(pde_conforming=config))
    monkeypatch.setattr(
        eng.PDEConformingBoxcodeEngine,
        "check_compatibility",
        staticmethod(lambda _w: (False, "a test")),
    )
    with pytest.raises(error, match="a test"):
        make(pde_conforming=config)


@pytest.mark.parametrize("precision", [None, "fp16", "fp32"])
def test_kernel_outside_the_families(
    fp64_queue, shared_table_cache, _q4_tree, precision
) -> None:
    q = 4
    *_, trav = _q4_tree
    wrangler = make_volume_fmm_wrangler(
        fp64_queue,
        trav,
        sk.LineOfCompressionKernel(3, 0),
        # Only the set-up is tested, so any table will do.
        shared_table_cache(3, "Laplace", q, queue=fp64_queue),
        q,
        fmm_order=4,
        kernel_extra_kwargs={"mu": 1.0, "nu": 0.3},
        precision=precision,
    )
    assert wrangler.near_field_choice.method == "plain"
    assert wrangler.near_field_report().method == "plain"


@needs_c
@pytest.mark.parametrize("threshold", [1, 512, 1024])
def test_choice_respects_forced_streaming(small_problem, threshold) -> None:
    """A stream threshold below 1024 bytes turns the default fold off."""
    make, solve = small_problem
    config = PDEConformingConfig(
        backend="loopty-c", list1_stream_threshold_bytes=threshold
    )
    method = "folded_pde" if threshold >= 1024 else "pde"
    wrangler = make(pde_conforming=config)
    assert wrangler.near_field_choice.method == method
    assert wrangler.near_field_report().method == method
    solve(wrangler)
    assert wrangler.near_field_report().method == method
    # A named method decides.
    wrangler = make(pde_conforming=config, near_field="folded_pde")
    solve(wrangler)
    assert wrangler.near_field_report().method == "folded_pde"


def test_named_fold_is_refused_with_the_documented_error(
    fp64_queue, small_problem, monkeypatch
) -> None:
    from volumential._runtime import precision as prec_mod
    from volumential.fmm.pde_conforming import engine as eng

    make, solve = small_problem
    both = r"near_field='folded_pde'.*Supported here: 'pde', 'plain'"
    for kwargs in (
        {"pde_conforming": {"orbit_resident_tables": False}},
        {"precision": "fp16"},
        {"precision": "fp16_mixed"},
    ):
        with pytest.raises(NearFieldUnsupportedError, match=both):
            make(near_field="folded_pde", **kwargs)
        # What the message names does work.
        wrangler = make(near_field="pde", **kwargs)
        solve(wrangler)
        assert wrangler.near_field_report().method == "pde"

    # ``precision="auto"`` with ``precision_tol=1e-3`` resolves to fp16 only
    # when the device has native FP16 (GPUs); on CPU it stays in fp32 so the
    # folded path remains supported.
    auto_coarse = {"precision": "auto", "precision_tol": 1e-3}
    if prec_mod.device_has_native_fp16(fp64_queue.device, backend="opencl"):
        with pytest.raises(NearFieldUnsupportedError, match=both):
            make(near_field="folded_pde", **auto_coarse)
        wrangler = make(near_field="pde", **auto_coarse)
        solve(wrangler)
        assert wrangler.near_field_report().method == "pde"
    else:
        wrangler = make(near_field="folded_pde", **auto_coarse)
        assert wrangler.precision_report is not None
        assert wrangler.precision_report.resolved == "fp32"
        solve(wrangler)
        assert wrangler.near_field_report().method == "folded_pde"
        # When native FP16 is present, auto+1e-3 resolves to fp16 and refuses
        # the fold with the same documented error.
        with monkeypatch.context() as patch:
            patch.setattr(
                prec_mod, "device_has_native_fp16", lambda *_a, **_kw: True
            )
            with pytest.raises(NearFieldUnsupportedError, match=both):
                make(near_field="folded_pde", **auto_coarse)

    # A refusal that only the set-up can find.
    def refuse(config, **_kwargs):
        if config.list1_fold is True:
            raise lf.List1FoldUnsupportedError("a test")
        return False

    monkeypatch.setattr(eng, "wants_orbit_fold", refuse)
    with pytest.raises(NearFieldUnsupportedError, match=both) as info:
        solve(make(near_field="folded_pde"))
    assert "a test" in str(info.value) and "list1_fold" not in str(info.value)
    # The older option keeps its own error.
    with pytest.raises(lf.List1FoldUnsupportedError, match="a test"):
        solve(make(pde_conforming={"list1_fold": True}))


def test_named_method_never_falls_back(small_problem, monkeypatch) -> None:
    """``"auto"`` may fall back and says so; a named method raises."""
    from volumential.fmm.pde_conforming import engine as eng

    make, solve = small_problem
    monkeypatch.setattr(eng, "_MAX_NODE_LEBESGUE", 1e-3)
    auto = make()
    ref = solve(make(near_field="plain"))
    assert np.array_equal(solve(auto), ref)
    rep = auto.near_field_report()
    assert rep.method == "plain" and "refused" in rep.rationale
    for method in ("pde", "folded_pde"):
        named = make(near_field=method)
        with pytest.raises(NearFieldUnsupportedError, match="Lebesgue") as info:
            solve(named)
        assert f"near_field={method!r}" in str(info.value)
        assert "Supported here: 'plain'" in str(info.value)

    # A check at construction.
    monkeypatch.setattr(
        eng.PDEConformingBoxcodeEngine,
        "check_compatibility",
        staticmethod(lambda _w: (False, "a test")),
    )
    assert "a test" in make().near_field_report().rationale
    for method in ("pde", "folded_pde"):
        with pytest.raises(NearFieldUnsupportedError, match="a test") as info:
            make(near_field=method)
        assert f"near_field={method!r}" in str(info.value)
        assert "Supported here: 'plain'" in str(info.value)


# }}}
