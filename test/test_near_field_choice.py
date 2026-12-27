# SPDX-License-Identifier: MIT
"""The choice of the near-field method: registry, selection, manager, solvers."""

from __future__ import annotations

from typing import get_args

import numpy as np
import pytest

import pyopencl.array as cla
import sumpy.kernel as sk

from volumential._runtime.native_c_backend import native_c_available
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
    assert not any(cap.adaptive for cap in sog.capabilities)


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
    with pytest.raises(NearFieldUnsupportedError, match="adaptive") as info:
        select_near_field_method(
            quad_order=6, adaptive=True, solver="wrangler", near_field="sog"
        )
    assert "'plain'" in str(info.value) and "'pde'" in str(info.value)
    with pytest.raises(NearFieldUnsupportedError, match="resolved density"):
        select_near_field_method(quad_order=6, density="any", near_field="pde")
    with pytest.raises(NearFieldUnsupportedError, match="only the wranglers"):
        select_near_field_method(quad_order=6, solver="uniform", near_field="plain")
    with pytest.raises(NearFieldUnsupportedError, match="helmholtz"):
        select_near_field_method("helmholtz", quad_order=6, solver="uniform")


@pytest.mark.parametrize(
    "bad",
    [
        {"near_field": "fast"},
        {"density": "smooth"},
        {"quad_order": 0},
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
    for extent in (0.25, 0.5):
        NearFieldManager(4, kernel="yukawa", kappa=2.0, box_extent=extent).get("svd")
    assert built[2:] == ["sog", "exact_orbit", "exact_orbit"]
    NearFieldManager(4, box_extent=0.25, use_cache=False).get("pde")
    assert built[-1] == "pde_conforming" and len(built) == 6
    clear_fast_native_volume_table_cache()
    NearFieldManager(4, box_extent=0.25).get("pde")
    assert len(built) == 7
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
    assert solver.config.factoring_mode == "pde_conforming"
    solver = FastNativeVolumeFMM(FastNativeVolumeFMMConfig(density="any", **kw))
    assert solver.near_field_choice.method == "folded_svd"
    assert solver.config.factoring_mode == "exact_orbit"
    solver = FastNativeVolumeFMM(density="any", near_field_max_bytes=2 * 10**6, **kw)
    assert solver.near_field_choice.method == "sog"
    assert solver.config.factoring_mode is None and solver.list1_table is None
    text = str(solver.near_field_report())
    assert "limit" in text and "not 'pde'" in text
    with pytest.raises(NearFieldUnsupportedError, match="Supported here"):
        FastNativeVolumeFMM(near_field="plain", **kw)
    with pytest.raises(NearFieldUnsupportedError, match="resolved"):
        FastNativeVolumeFMM(near_field="folded_pde", density="any", **kw)


@needs_c
def test_older_options_still_decide(monkeypatch) -> None:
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
    # A solver can be built again from its own configuration.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    small = estimate_near_field_memory("pde", quad_order=6, n_boxes=64).total_bytes
    solver = FastNativeVolumeFMM(near_field_max_bytes=small, **kw)
    assert solver.near_field_choice.method == "pde"
    again = FastNativeVolumeFMM(solver.config)
    assert again.near_field_choice.method == "pde"
    for bad in (
        {"near_field": "sog", "factoring_mode": "exact_orbit"},
        {"near_field": "pde", "factoring_mode": "exact_orbit"},
        {"near_field": "folded_pde", "list1_fold": False},
        {"near_field": "sog", "list1_fold": True},
    ):
        with pytest.raises(ValueError, match="contradicts"):
            FastNativeVolumeFMM(**kw, **bad)


@needs_c
@pytest.mark.parametrize("n_level", [2, 3])
@pytest.mark.parametrize("q", [3, 4, 6, 8])
def test_memory_estimates(q, n_level) -> None:
    """The estimates are upper bounds, and not far off."""
    for method in UNIFORM:
        solver = FastNativeVolumeFMM(level=n_level, quad_order=q, near_field=method)
        n = 2**n_level
        solver.solve(np.ones((n, n, n, q**3)), include_far=False)
        rep = solver.near_field_report()
        est = estimate_near_field_memory(
            method, quad_order=q, n_boxes=n**3, tol=solver.config.tol, n_threads=1
        )
        used = rep.table_bytes + rep.work_bytes
        assert rep.table_bytes <= est.table_bytes
        # Each thread may add a few megabytes of rows to the folded methods.
        assert used <= est.total_bytes + 40e6 * NEAR_FIELD_REGISTRY[method].folded
        assert est.total_bytes <= 6 * used + 5e6


# }}}


# {{{ the wranglers


def _tree(queue, q, level=2):
    mesh = MeshGen3D(q, level, -0.5, 0.5, queue=queue)
    return build_geometry_info(queue.context, queue, 3, q, mesh, a=-0.5, b=0.5)


@pytest.fixture
def small_problem(fp64_queue, shared_table_cache):
    q = 4
    pts, wts, _tree_obj, trav = _tree(fp64_queue, q)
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
    named = make(near_field="pde")
    with pytest.raises(NearFieldUnsupportedError, match="Lebesgue"):
        solve(named)

    # A check at construction.
    monkeypatch.setattr(
        eng.PDEConformingBoxcodeEngine,
        "check_compatibility",
        staticmethod(lambda _w: (False, "a test")),
    )
    assert "a test" in make().near_field_report().rationale
    for method in ("pde", "folded_pde"):
        with pytest.raises(ValueError, match="a test"):
            make(near_field=method)


# }}}
