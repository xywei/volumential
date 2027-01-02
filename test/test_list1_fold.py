# SPDX-License-Identifier: MIT
"""Folded List 1 (:mod:`volumential.fmm.list1_fold`) against the unfolded paths.

The fold is an exact identity, so every comparison with the unfolded path is at
rounding level. The unfolded paths are compared with exact solutions elsewhere;
two tests here do the same for the folded path.
"""

from __future__ import annotations

import copy
import gc
import pickle
import threading

import numpy as np
import pytest
from lanky.ledger import Status

import pyopencl.array as cla
import sumpy.kernel as sk

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm import FPNDSumpyExpansionWrangler, list1_fold as lf
from volumential.fmm._list1_fold_kernels import list1_fold_schedule
from volumential.fmm.fast_native_fmm import FastNativeVolumeFMM
from volumential.fmm.list1_factored_table import (
    ALL_NONSELF_OFFSETS_3D,
    CANONICAL_NONSELF_OFFSETS_3D,
    List1FactoredConfig,
    List1FactoredTable,
    build_canonical_dense_list1_tables,
    build_list1_factored_table,
    reconstruct_dense_neighbor_via_b3,
)
from volumential.fmm.list1_fold import (
    FoldPattern,
    List1FoldPlan,
    List1FoldUnsupportedError,
    parity_sign,
)
from volumential.fmm.pde_conforming import (
    PDEConformingConfig,
    kernels as pde_kernels,
)
from volumential.fmm.pde_conforming._native_c import (
    run_orbit_resident_list1_native_c,
)
from volumential.fmm.pde_conforming._orbit_fold import (
    OrbitFold,
    run_folded_orbit_list1,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info


pytestmark = pytest.mark.skipif(
    not native_c_available(), reason="the folded List 1 needs a C99 compiler"
)

#: Allowed relative difference (max norm) between folded and unfolded, with the
#: same tables. Measured: at most 1e-15 in double and 3e-7 in single precision.
_TOL = {"d": 1e-14, "D": 1e-14, "f": 3e-6, "F": 3e-6}


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# {{{ the plan and its kernels


_SIZES = {
    "arrange": (),
    "sources": (("n_in", 8),),
    "products": (("width", 8),),
    "targets": (("n_out", 8), ("width", 8)),
    "finish": (),
}


@pytest.mark.parametrize("dtype", ["<f8", "<f4"])
@pytest.mark.parametrize("kind", sorted(_SIZES))
def test_fold_kernels_have_no_refuted_facts(kind: str, dtype: str) -> None:
    """Bounds, races and write conflicts, for every schedule of one kernel."""
    for form in (
        {"target": "c", "rows": 6},
        {"target": "c", "rows": 12},
        {"target": "opencl", "rows": 8, "wg": 1},
        {"target": "opencl", "rows": 8, "wg": 32},
    ):
        sched = list1_fold_schedule(kind, dtype, sizes=_SIZES[kind], **form)
        ok, reason = sched.buildable
        assert ok, (form, reason)
        assert not [f for f in sched.facts() if f.status is Status.REFUTED]


def _random(rng, shape, dtype) -> np.ndarray:
    out = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        out = out + 1j * rng.standard_normal(shape)
    return out.astype(dtype)


def _brute_force(patterns, src_par, tgt_par, src, n_tbox) -> np.ndarray:
    """Add pair after pair: ``scale D(e) T D(e)`` applied to the source."""
    out = np.zeros((n_tbox, tgt_par.size), dtype=np.result_type(src, np.float64))
    for pat in patterns:
        for t, s, e, c in zip(pat.tbox, pat.sbox, pat.code, pat.scale, strict=True):
            row = (src[s] * parity_sign(e, src_par)) @ pat.matrix
            out[t] += c * row * parity_sign(e, tgt_par)
    return out


@pytest.mark.parametrize(
    ("dtype", "tol"),
    [
        (np.float64, 1e-14),
        (np.float32, 5e-6),
        (np.complex128, 1e-14),
        (np.complex64, 5e-6),
    ],
)
def test_plan_matches_pair_by_pair_sum(fp64_queue, dtype, tol) -> None:
    """Any pairs, any codes: missing images, repeated pairs, unequal scales.

    One plan runs in C and in OpenCL, there with the schedule for CPUs and with
    the one for GPUs, for one and for several right-hand sides.
    """
    rng = np.random.default_rng(3)
    n_src, n_tgt, n_s, n_t = 45, 37, 40, 50
    src_par, tgt_par = rng.integers(0, 8, n_src), rng.integers(0, 8, n_tgt)
    patterns = []
    for zero_axes in ((), (0,), (0, 2), (0, 1, 2)):
        mat = _random(rng, (n_src, n_tgt), dtype)
        # Even in the axes where the offset is zero, as for a real table.
        for ax in zero_axes:
            odd = (src_par[:, None] ^ tgt_par[None, :]) >> ax & 1
            mat[odd == 1] = 0
        n = 90
        patterns.append(
            FoldPattern(
                mat,
                rng.integers(0, n_t, n),
                rng.integers(0, n_s, n),
                rng.integers(0, 8, n),
                rng.uniform(0.5, 2.0, n),
            )
        )
    # Every target once and few sources: this one is scattered.
    n = 48
    patterns.append(
        FoldPattern(
            _random(rng, (n_src, n_tgt), dtype),
            rng.permutation(n_t)[:n],
            np.arange(n) % 5,
            rng.integers(0, 8, n),
            rng.uniform(0.5, 2.0, n),
        )
    )
    # Empty patterns and zero matrices do nothing.
    none = np.zeros(0, dtype=np.int64)
    patterns.append(FoldPattern(mat, none, none, none, np.zeros(0)))
    one = np.zeros(1, dtype=np.int64)
    patterns.append(FoldPattern(np.zeros_like(mat), one, one, one, np.ones(1)))

    plan = List1FoldPlan(
        patterns, src_par, tgt_par, n_sbox=n_s, n_tbox=n_t, dtype=dtype
    )
    src = _random(rng, (n_s, n_src), dtype)
    ref = _brute_force(patterns, src_par, tgt_par, src, n_t)
    assert _rel(plan.apply(src), ref) < tol
    # A second apply starts from zero again.
    assert _rel(plan.apply(2 * src), 2 * ref) < tol
    many = _random(rng, (n_s, 3, n_src), dtype)
    refs = np.stack(
        [
            _brute_force(patterns, src_par, tgt_par, many[:, k], n_t)
            for k in range(3)
        ],
        axis=1,
    )
    assert _rel(plan.apply(many), refs) < tol
    for form in ("cpu", "gpu"):
        out = cla.empty(fp64_queue, refs.shape, dtype=np.dtype(dtype))
        for fac in (1, 2):
            dev = cla.to_device(fp64_queue, (fac * many).astype(dtype))
            plan.apply_opencl(fp64_queue, dev, out, transform=form).wait()
            assert _rel(out.get(fp64_queue), fac * refs) < tol
    assert plan.device_bytes > plan.report.table_bytes
    assert plan.report.n_products < plan.report.n_pairs
    assert plan.report.multiplications < plan.report.pair_multiplications


def test_plan_picks_scatter_for_one_source_with_mirrored_targets() -> None:
    """Eight mirrored targets of one source need one product, not eight."""
    rng = np.random.default_rng(0)
    par = np.arange(16) % 8
    eight = np.arange(8)
    pat = FoldPattern(
        rng.standard_normal((16, 16)), eight, np.zeros(8, int), eight, np.ones(8)
    )
    plan = List1FoldPlan([pat], par, par, n_sbox=1, n_tbox=8, dtype=np.float64)
    assert plan.report.n_products == 1
    src = rng.standard_normal((1, 16))
    assert _rel(plan.apply(src), _brute_force([pat], par, par, src, 8)) < 1e-14


def test_plan_survives_pickle_and_deepcopy() -> None:
    """The compiled calls are left out of the state and bound again."""
    rng = np.random.default_rng(0)
    par = np.arange(16) % 8
    eight = np.arange(8)
    pat = FoldPattern(
        rng.standard_normal((16, 16)), np.zeros(8, int), eight, eight, np.ones(8)
    )
    plan = List1FoldPlan([pat], par, par, n_sbox=8, n_tbox=1, dtype=np.float64)
    src = rng.standard_normal((8, 16))
    ref = plan.apply(src)
    for other in (pickle.loads(pickle.dumps(plan)), copy.deepcopy(plan)):
        assert np.array_equal(other.apply(src), ref)


def test_plan_rejects_wrong_shapes_and_dtypes() -> None:
    par = np.zeros(4, dtype=int)
    one = np.zeros(1, dtype=int)
    pat = FoldPattern(np.ones((4, 5)), one, one, one, np.ones(1))
    with pytest.raises(ValueError, match="pattern matrix has shape"):
        List1FoldPlan([pat], par, par, n_sbox=1, n_tbox=1, dtype=np.float64)
    with pytest.raises(ValueError, match="unsupported dtype"):
        List1FoldPlan([], par, par, n_sbox=1, n_tbox=1, dtype=np.float16)
    plan = List1FoldPlan([], par, par, n_sbox=2, n_tbox=1, dtype=np.float64)
    assert not plan.apply(np.ones((2, 4))).any()
    with pytest.raises(ValueError, match="expected source modes"):
        plan.apply(np.ones((1, 4)))
    for n_sbox, n_tbox in ((0, 1), (1, 0), (0, 0)):
        plan = List1FoldPlan(
            [], par, par, n_sbox=n_sbox, n_tbox=n_tbox, dtype=np.float64
        )
        for rhs in ((), (3,)):
            res = plan.apply(np.ones((n_sbox, *rhs, 4)))
            assert res.shape == (n_tbox, *rhs, 4)
            assert not res.any()


# }}}


# {{{ orbit-resident tables: every case of the three size relations


_ORBIT_FIXTURE_CACHE: dict[tuple, tuple] = {}
_TREE_CACHE: dict[tuple, tuple] = {}


@pytest.fixture(scope="module", autouse=True)
def _clear_list1_fold_module_caches():
    yield
    _ORBIT_FIXTURE_CACHE.clear()
    _TREE_CACHE.clear()
    gc.collect()


def _orbit_fixture(queue, **kwargs):
    key = (
        id(queue),
        tuple(
            (
                k,
                v
                if isinstance(v, (int, float, str, bool, type(None)))
                else repr(v),
            )
            for k, v in sorted(kwargs.items())
        ),
    )
    if key in _ORBIT_FIXTURE_CACHE:
        return _ORBIT_FIXTURE_CACHE[key]
    try:
        from test_wave9d_pde_orbit_vram import _build_problem_fixture
    except ImportError:
        from test.test_wave9d_pde_orbit_vram import _build_problem_fixture

    fix = _build_problem_fixture(queue, n_tboxes=40, **kwargs)
    plan = pde_kernels.build_pde_list1_orbit_plan(
        queue,
        fix["csr_starts"],
        fix["pair_sbox"],
        fix["pair_cids"],
        fix["pair_scale"],
        fix["orbit_tables"],
        tile_b=4,
    )
    _ORBIT_FIXTURE_CACHE[key] = (fix, plan)
    return fix, plan


@pytest.mark.parametrize(
    ("dim", "q", "knl", "kkw", "dtype", "extra"),
    [
        (2, 6, sk.LaplaceKernel(2), {}, np.float64, {}),
        (3, 4, sk.LaplaceKernel(3), {}, np.float64, {}),
        (3, 6, sk.LaplaceKernel(3), {}, np.float64, {"svd_tol": 1e-12}),
        (3, 6, sk.LaplaceKernel(3), {}, np.float64, {"allow_sd": False}),
        (3, 6, sk.LaplaceKernel(3), {}, np.float32, {}),
        (3, 4, sk.YukawaKernel(3), {"lam": 1.5}, np.float64, {}),
        (3, 4, sk.HelmholtzKernel(3), {"k": 2.5}, np.complex128, {}),
        (3, 4, sk.HelmholtzKernel(3), {"k": 2.5}, np.complex64, {}),
        (3, 4, sk.AxisTargetDerivative(0, sk.LaplaceKernel(3)), {}, np.float64, {}),
        (
            3,
            4,
            sk.StokesletComponentKernel(3, 0, 1),
            {"mu": 1.0},
            np.float64,
            {"pde_order": 4},
        ),
    ],
)
def test_orbit_fold_matches_pairwise_apply(
    fp64_queue, dim, q, knl, kkw, dtype, extra
) -> None:
    """Random pairs over all table cases: dense, low-rank, real and complex."""
    fix, plan = _orbit_fixture(
        fp64_queue,
        dim=dim,
        q=q,
        knl=knl,
        kkw=kkw,
        out_dtype=dtype,
        is_complex_kernel=np.dtype(dtype).kind == "c",
        **extra,
    )
    if "svd_tol" in extra:
        assert fix["orbit_tables"].uses_svd
    dt = np.dtype(dtype)
    n_src = fix["orbit_tables"].src_mode_parity_dev.shape[0]
    n_box = int(np.max(fix["pair_sbox"])) + 1
    src = _random(np.random.default_rng(1), (n_box, n_src), dt)
    ref = np.empty((fix["n_tboxes"] + plan.pad_rows, fix["n_tgt"]), dtype=dt)
    run_orbit_resident_list1_native_c(
        src, fix["orbit_tables"], plan, ref, queue=fp64_queue
    )
    fold = OrbitFold(fp64_queue, fix["orbit_tables"], plan, dt)
    out = fold.apply(src, np.empty_like(ref))
    err = _rel(out[: fix["n_tboxes"]], ref[: fix["n_tboxes"]])
    assert err < _TOL[dt.char], err


def _dev_random(queue, rng, shape, dtype):
    return cla.to_device(queue, _random(rng, shape, dtype))


@pytest.mark.parametrize("transform", ["cpu", "gpu"])
@pytest.mark.parametrize(
    ("dim", "q", "knl", "kkw", "dtype", "extra"),
    [
        (2, 6, sk.LaplaceKernel(2), {}, np.float64, {}),
        (3, 4, sk.LaplaceKernel(3), {}, np.float64, {}),
        (3, 6, sk.LaplaceKernel(3), {}, np.float64, {"svd_tol": 1e-12}),
        (3, 4, sk.LaplaceKernel(3), {}, np.float32, {}),
        (3, 4, sk.HelmholtzKernel(3), {"k": 2.5}, np.complex128, {}),
        (3, 4, sk.HelmholtzKernel(3), {"k": 2.5}, np.complex64, {}),
    ],
)
def test_opencl_fold_matches_opencl_pairwise_apply(
    fp64_queue, dim, q, knl, kkw, dtype, extra, transform
) -> None:
    """The OpenCL path folded and unfolded, for one and for three densities."""
    fix, plan = _orbit_fixture(
        fp64_queue,
        dim=dim,
        q=q,
        knl=knl,
        kkw=kkw,
        out_dtype=dtype,
        is_complex_kernel=np.dtype(dtype).kind == "c",
        **extra,
    )
    dt = np.dtype(dtype)
    tables = fix["orbit_tables"]
    n_src = tables.src_mode_parity_dev.shape[0]
    n_box = int(np.max(fix["pair_sbox"])) + 1
    n_t, n_row = fix["n_tboxes"], fix["n_tboxes"] + plan.pad_rows
    rng = np.random.default_rng(1)
    many = _dev_random(fp64_queue, rng, (n_box, 3, n_src), dt)
    res = {}
    for fold in (False, True):
        out = cla.zeros(fp64_queue, (n_row, 3, fix["n_tgt"]), dt)
        pde_kernels.run_orbit_resident_list1_batch(
            fp64_queue,
            many,
            tables,
            plan,
            out,
            transform=transform if fold else "cpu",
            fold=fold,
        ).wait()
        res[fold] = out.get(fp64_queue)[:n_t]
    assert _rel(res[True], res[False]) < _TOL[dt.char]
    one = cla.to_device(fp64_queue, many.get(fp64_queue)[:, 1].copy())
    out = cla.zeros(fp64_queue, (n_row, fix["n_tgt"]), dt)
    pde_kernels.run_orbit_resident_list1(
        fp64_queue, one, tables, plan, out, transform=transform, fold=True
    ).wait()
    assert _rel(out.get(fp64_queue)[:n_t], res[False][:, 1]) < _TOL[dt.char]


def test_opencl_fold_waits_for_earlier_events(fp64_queue) -> None:
    """On an out-of-order queue only the events order the stages."""
    import pyopencl as cl

    fix, plan = _orbit_fixture(
        fp64_queue, dim=3, q=4, knl=sk.LaplaceKernel(3), out_dtype=np.float64
    )
    tables = fix["orbit_tables"]
    n_src = tables.src_mode_parity_dev.shape[0]
    n_box = int(np.max(fix["pair_sbox"])) + 1
    loose = cl.CommandQueue(
        fp64_queue.context,
        properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE,
    )
    x = np.random.default_rng(1).standard_normal((n_box, n_src))
    given = cla.to_device(loose, x)
    src = cla.to_device(loose, np.full_like(x, np.nan))
    n_t = fix["n_tboxes"]
    out = cla.zeros(loose, (n_t + plan.pad_rows, fix["n_tgt"]), np.float64)
    # The first run compiles, so that the second one reaches the queue at once.
    run_folded_orbit_list1(loose, given, tables, plan, out).wait()
    gate = cl.UserEvent(loose.context)
    timer = threading.Timer(
        0.2, gate.set_status, (cl.command_execution_status.COMPLETE,)
    )
    timer.start()
    late = cl.enqueue_copy(loose, src.base_data, given.base_data, wait_for=[gate])
    run_folded_orbit_list1(loose, src, tables, plan, out, wait_for=[late]).wait()
    ref = OrbitFold(fp64_queue, tables, plan, np.float64).apply(
        x, np.empty(out.shape)
    )
    assert _rel(out.get(loose)[:n_t], ref[:n_t]) < _TOL["d"]


# }}}


# {{{ the engine on uniform and graded trees


def _tree(queue, q: int, nlevels: int, n_refine: int):
    """Uniform mesh on the unit cube, then *n_refine* rounds near a point."""
    key = (id(queue), q, nlevels, n_refine)
    if key in _TREE_CACHE:
        return _TREE_CACHE[key]
    mesh = MeshGen3D(q, nlevels, a=-0.5, b=0.5, queue=queue)
    for _ in range(n_refine):
        dist = np.linalg.norm(mesh.get_cell_centers() - 0.11, axis=1)
        mesh.update_mesh(
            -dist, top_fraction_of_cells=0.05, bottom_fraction_of_cells=0.0
        )
    q_pts, q_w, tree, trav = build_geometry_info(
        queue.context, queue, 3, q, mesh, a=-0.5, b=0.5
    )
    pts = np.stack([ax.get(queue) for ax in q_pts], axis=0)
    res = (pts, q_w.get(queue), tree, trav)
    _TREE_CACHE[key] = res
    return res


def _solver(
    queue,
    trav,
    q,
    table,
    *,
    kernel="laplace",
    param=0.0,
    tol=1e-6,
    backend="loopty-c",
    **pde,
):
    """Return an object whose near field is the PDE-conforming engine."""
    from volumential.fmm.exp_m2l import make_exp_m2l_solver

    precision = pde.pop("solver_precision", "fp64")
    if kernel == "helmholtz":
        try:
            from test_pde_conforming_3d_accuracy import _tree_indep
        except ImportError:
            from test.test_pde_conforming_3d_accuracy import _tree_indep
        return FPNDSumpyExpansionWrangler(
            _tree_indep(queue.context, sk.HelmholtzKernel(3)),
            queue,
            trav,
            np.complex128,
            lambda *_: 6,
            table,
            q,
            kernel_extra_kwargs={"k": param},
            pde_conforming=PDEConformingConfig(backend=backend, **pde),
        )
    kw = {}
    if kernel == "yukawa":
        kw = {"kernel": sk.YukawaKernel(3), "kernel_extra_kwargs": {"lam": param}}
    return make_exp_m2l_solver(
        queue,
        trav,
        quad_order=q,
        near_field_table=table,
        tol=tol,
        backend=backend,
        precision=precision,
        pde_conforming=dict(pde),
        **kw,
    )


def _tables(queue, get_table, q, kernel, param, tree):
    if kernel == "laplace":
        return get_table(3, "Laplace", q, queue=queue)
    lam = {"lam": param} if kernel == "yukawa" else {"k": param}
    knl = {"yukawa": sk.YukawaKernel, "helmholtz": sk.HelmholtzKernel}[kernel](3)
    dtype = np.float64 if kernel == "yukawa" else np.complex128
    return [
        get_table(
            3,
            kernel.capitalize(),
            q,
            source_box_level=lv,
            dtype=dtype,
            queue=queue,
            sumpy_knl=knl,
            **lam,
        )
        for lv in range(int(tree.nlevels))
    ]


def _near_field(queue, solver, f):
    """Return the List 1 potential of nodal values *f*, and the engine."""
    assert solver._pde_conforming_active()
    engine = solver._pde_conforming_engine
    dens = (
        cla.to_device(queue, f)
        if isinstance(solver, FPNDSumpyExpansionWrangler)
        else [f]
    )
    out = engine.eval_direct(dens)[0]
    if isinstance(out, np.ndarray) and out.dtype.hasobject:
        out = out[0]
    return np.asarray(out.get(queue) if hasattr(out, "get") else out), engine


@pytest.mark.parametrize(
    ("kernel", "param", "q", "n_refine", "precision"),
    [
        ("laplace", 0.0, 4, 0, "fp64"),
        ("laplace", 0.0, 4, 2, "fp64"),
        ("laplace", 0.0, 6, 2, "fp64"),
        ("laplace", 0.0, 8, 1, "fp64"),
        ("laplace", 0.0, 6, 1, "fp32"),
        ("yukawa", 3.0, 4, 1, "fp64"),
        ("helmholtz", 3.0, 4, 1, "fp64"),
    ],
)
def test_engine_folded_matches_unfolded(
    fp64_queue, shared_table_cache, kernel, param, q, n_refine, precision
) -> None:
    """Same tables, same density, with real tables of the kernel.

    A graded tree has equal, finer and coarser sources, missing neighbours at
    the domain boundary, and mirror images of another size.
    """
    pts, _w, tree, trav = _tree(fp64_queue, q, 3, n_refine)
    table = _tables(fp64_queue, shared_table_cache, q, kernel, param, tree)
    dtype = np.complex128 if kernel == "helmholtz" else np.float64
    f = (np.sin(9.0 * pts[0]) * np.exp(pts[1]) + pts[2]).astype(dtype)
    out = {}
    for fold in (False, True, "auto"):
        solver = _solver(
            fp64_queue,
            trav,
            q,
            table,
            kernel=kernel,
            param=param,
            solver_precision=precision,
            list1_fold=fold,
        )
        out[fold], engine = _near_field(fp64_queue, solver, f)
        assert engine.uses_folded_list1 == (fold is not False)
    plans = [st.orbit_plan._list1_fold.plan for st in engine._target_states]
    assert all(p.report.n_products < p.report.n_pairs for p in plans)
    # The same engine without the fold: identical tables.
    engine.uses_folded_list1 = False
    pairs, _ = _near_field(fp64_queue, solver, f)
    assert _rel(out["auto"], pairs) < _TOL["f" if precision == "fp32" else "d"]
    # Another engine: its tables were projected again, with other rounding.
    for fold in (True, "auto"):
        assert _rel(out[fold], out[False]) < (2e-5 if precision == "fp32" else 1e-11)


def _wrangler(queue, trav, q, table, **pde):
    """Return a wrangler with its engine; it takes several densities at once."""
    try:
        from test_pde_conforming_3d_accuracy import _tree_indep
    except ImportError:
        from test.test_pde_conforming_3d_accuracy import _tree_indep
    solver = FPNDSumpyExpansionWrangler(
        _tree_indep(queue.context, sk.LaplaceKernel(3)),
        queue,
        trav,
        np.float64,
        lambda *_: 6,
        table,
        q,
        pde_conforming=PDEConformingConfig(**pde),
    )
    assert solver._pde_conforming_active()
    return solver, solver._pde_conforming_engine


@pytest.mark.parametrize("backend", ["loopty-c", "opencl"])
@pytest.mark.parametrize("n_refine", [0, 1])
def test_several_densities_are_folded(
    fp64_queue, shared_table_cache, monkeypatch, backend, n_refine
) -> None:
    """``True`` reaches the apply with several right-hand sides.

    It used to build the tables of the folded path and then run the unfolded
    batch. ``"auto"`` folds the batch in C and leaves it unfolded in OpenCL.
    """
    q = 4
    pts, _w, _tree_obj, trav = _tree(fp64_queue, q, 3, n_refine)
    table = shared_table_cache(3, "Laplace", q, queue=fp64_queue)
    used: list[str] = []
    for name in ("apply", "apply_opencl"):
        orig = getattr(List1FoldPlan, name)

        def counted(self, *args, _orig=orig, _name=name, **kwargs):
            used.append(_name)
            return _orig(self, *args, **kwargs)

        monkeypatch.setattr(List1FoldPlan, name, counted)
    f = np.random.default_rng(0).standard_normal((3, pts.shape[1]))
    dev = cla.to_device(fp64_queue, f)
    out = {}
    folded = "apply" if backend == "loopty-c" else "apply_opencl"
    for fold in (False, "auto", True):
        solver, engine = _wrangler(
            fp64_queue, trav, q, table, backend=backend, list1_fold=fold
        )
        used.clear()
        pot = engine.eval_direct_batch(dev)[0][0].get(fp64_queue)
        out[fold] = np.asarray(pot)
        folds = fold is True or (fold == "auto" and backend == "loopty-c")
        assert engine.uses_folded_list1 is folds
        assert used == ([folded] if folds else [])
        assert (engine.list1_fold_bytes > 0) is folds
        one, _ = _near_field(fp64_queue, solver, f[1])
        assert _rel(out[fold][1], one) < 1e-12
    # Other engines have projected their tables again, with other rounding.
    assert _rel(out[True], out[False]) < 1e-11
    assert _rel(out["auto"], out[False]) < 1e-11


def test_opencl_engine_folds_only_when_asked(fp64_queue, shared_table_cache) -> None:
    """``"auto"`` keeps the unfolded OpenCL path; ``True`` gives the same field."""
    q = 6
    pts, _w, tree, trav = _tree(fp64_queue, q, 3, 1)
    table = _tables(fp64_queue, shared_table_cache, q, "laplace", 0.0, tree)
    f = np.sin(9.0 * pts[0]) * np.exp(pts[1]) + pts[2]
    out = {}
    for fold in (False, "auto", True):
        solver = _solver(
            fp64_queue, trav, q, table, backend="opencl", list1_fold=fold
        )
        out[fold], engine = _near_field(fp64_queue, solver, f)
        assert engine.uses_folded_list1 is (fold is True)
    fold_state = engine._target_states[0].orbit_plan._list1_fold
    assert fold_state.device_bytes > 0
    assert engine.list1_fold_bytes >= fold_state.device_bytes
    engine.uses_folded_list1 = False
    pairs, _ = _near_field(fp64_queue, solver, f)
    assert _rel(out[True], pairs) < _TOL["d"]
    assert _rel(out[True], out[False]) < 1e-11


def test_engine_folded_reaches_exact_potential(
    fp64_queue, shared_table_cache
) -> None:
    """Independent reference: a compactly supported exact pair, graded tree."""
    try:
        from test_pde_conforming_3d_accuracy import _density
    except ImportError:
        from test.test_pde_conforming_3d_accuracy import _density
    q = 6
    pts, w, _, trav = _tree(fp64_queue, q, 4, 1)
    table = shared_table_cache(3, "Laplace", q, queue=fp64_queue)
    f, u = _density("bump", pts)
    err = {}
    for name, pde in (
        ("fold", {"list1_fold": True}),
        ("pairs", {"list1_fold": False}),
    ):
        solver = _solver(fp64_queue, trav, q, table, tol=1e-9, **pde)
        pot = solver.solve(
            cla.to_device(fp64_queue, f * w), cla.to_device(fp64_queue, f)
        )
        pot = np.asarray(pot.get(fp64_queue) if hasattr(pot, "get") else pot)
        err[name] = _rel(pot, u)
    assert err["fold"] < 3e-5
    assert abs(err["fold"] - err["pairs"]) < 1e-10


# }}}


# {{{ factored table and uniform solver


@pytest.mark.parametrize("mode", ["pde_conforming", "exact_orbit"])
@pytest.mark.parametrize(
    ("q", "kernel", "param"),
    [
        (3, "laplace", 0.0),
        (4, "laplace", 0.0),
        (6, "laplace", 0.0),
        (4, "yukawa", 2.0),
        (6, "yukawa", 2.0),
        (4, "helmholtz", 2.0),
    ],
)
def test_apply_grid_folded_matches_unfolded(q, kernel, param, mode) -> None:
    """Open and periodic grids, also with fewer than three boxes on an axis."""
    table = build_list1_factored_table(
        List1FactoredConfig(q, kernel=kernel, param=param, factoring_mode=mode)
    )
    rng = np.random.default_rng(2)
    for shape in ((4, 3, 5), (2, 1, 3), (1, 1, 1)):
        f = rng.standard_normal((*shape, q**3))
        for periodic in (False, True):
            ref = table.apply_grid(f, periodic=periodic, list1_fold=False)
            out = table.apply_grid(f, periodic=periodic, list1_fold=True)
            assert out.shape == ref.shape and out.dtype == ref.dtype
            assert _rel(out, ref) < 1e-13


@pytest.mark.parametrize("mode", ["pde_conforming", "exact_orbit"])
def test_apply_grid_folded_complex_density_and_fp32_input(mode) -> None:
    table = build_list1_factored_table(List1FactoredConfig(4, factoring_mode=mode))
    rng = np.random.default_rng(5)
    f = rng.standard_normal((3, 3, 2, 64)) + 1j * rng.standard_normal((3, 3, 2, 64))
    for dens in (f, f.real.astype(np.float32), f.astype(np.complex64)):
        ref = table.apply_grid(dens, list1_fold=False)
        out = table.apply_grid(dens, list1_fold=True)
        assert out.dtype == ref.dtype
        assert _rel(out, ref) < 1e-13


def test_factored_table_pickles_and_reports_after_a_folded_apply() -> None:
    """The fold is left out of copies and has its own memory entry."""
    table = build_list1_factored_table(List1FactoredConfig(4))
    before = table.memory_report()
    assert before.list1_fold_bytes == 0
    f = np.random.default_rng(1).standard_normal((3, 3, 3, 64))
    ref = table.apply_grid(f, list1_fold=True)
    after = table.memory_report()
    fold = next(iter(table._grid_folds.values()))
    assert after.list1_fold_bytes == fold.nbytes > 0
    exact = build_list1_factored_table(
        List1FactoredConfig(4, factoring_mode="exact_orbit")
    )
    exact.apply_grid(f, list1_fold=True)
    fold = next(iter(exact._grid_folds.values()))
    plans = fold.plan.nbytes + fold._self_plan.nbytes
    assert fold.nbytes >= plans + fold._oct_dst.nbytes
    assert after.factored_total_bytes == before.factored_total_bytes
    for other in (pickle.loads(pickle.dumps(table)), copy.deepcopy(table)):
        assert not other._grid_folds
        assert np.array_equal(other.apply_grid(f, list1_fold=True), ref)
    assert table._grid_folds


def test_apply_grid_folded_exact_orbit_matches_dense_matrices() -> None:
    """Independent reference: the sum over dense, unfactored box matrices."""
    q = 4
    t_self, canon = build_canonical_dense_list1_tables(q)
    table = List1FactoredTable.from_canonical_tables(
        List1FactoredConfig(q, factoring_mode="exact_orbit", list1_fold=True),
        t_self,
        {d: canon[d] for d in CANONICAL_NONSELF_OFFSETS_3D},
    )
    f = np.random.default_rng(7).standard_normal((3, 2, 4, q**3))
    ref = f @ t_self.T
    for delta in ALL_NONSELF_OFFSETS_3D:
        mat = reconstruct_dense_neighbor_via_b3(canon, delta, q)
        for t in np.ndindex(f.shape[:3]):
            s = tuple(a - d for a, d in zip(t, delta, strict=True))
            if all(0 <= a < n for a, n in zip(s, f.shape[:3], strict=True)):
                ref[t] += mat @ f[s]
    assert _rel(table.apply_grid(f), ref) < 1e-12


@pytest.mark.parametrize("mode", ["pde_conforming", "exact_orbit"])
def test_uniform_solver_folded_matches_unfolded(mode) -> None:
    f = np.random.default_rng(4).standard_normal((4, 4, 4, 125))
    kw = {
        "level": 2,
        "quad_order": 5,
        "tol": 1e-6,
        "factoring_mode": mode,
        "precision": "fp64",
    }
    ref = FastNativeVolumeFMM(list1_fold=False, **kw)
    assert not ref.uses_folded_list1
    u_ref = ref.solve(f)
    for c_driver in (True, False):
        fold = FastNativeVolumeFMM(
            list1_fold=True, use_c_list1_driver=c_driver, **kw
        )
        assert fold.uses_folded_list1 and fold.config.list1_fold is True
        assert _rel(fold.solve(f), u_ref) < 1e-13


# }}}


# {{{ the option


def test_option_values() -> None:
    assert PDEConformingConfig().list1_fold == "auto"
    assert List1FactoredConfig(4).list1_fold == "auto"
    assert lf.validate_list1_fold(np.bool_(True)) is True
    assert lf.validate_list1_fold(np.bool_(False)) is False
    assert lf.validate_list1_fold("auto") == "auto"
    for bad in ("yes", 1, 0, None):
        with pytest.raises(ValueError, match="list1_fold"):
            lf.validate_list1_fold(bad)
        with pytest.raises(ValueError, match="list1_fold"):
            PDEConformingConfig(list1_fold=bad)
        with pytest.raises(ValueError, match="list1_fold"):
            List1FactoredConfig(4, list1_fold=bad)
        if bad is not None:
            with pytest.raises(ValueError, match="list1_fold"):
                FastNativeVolumeFMM(level=1, quad_order=2, list1_fold=bad)
    # Validation must also fire on empty grids in apply_grid
    table = build_list1_factored_table(List1FactoredConfig(3))
    with pytest.raises(ValueError, match="list1_fold"):
        table.apply_grid(np.zeros((0, 0, 0, 27)), list1_fold="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("q", "n", "folds"),
    [
        (8, 1, False),
        (8, 2, True),
        (7, 2, False),
        (3, 4, False),
        (4, 4, True),
        (3, 8, False),
        (3, 16, False),
        (4, 8, True),
        (2, 8, False),
    ],
)
def test_auto_leaves_very_small_grids_alone(q: int, n: int, folds: bool) -> None:
    assert lf.folds_uniform_grid("auto", quad_order=q, n_boxes=n**3) is folds
    assert lf.folds_uniform_grid(True, quad_order=q, n_boxes=n**3)
    if n > 2:
        return
    for choice in ("auto", True):
        table = build_list1_factored_table(List1FactoredConfig(4, list1_fold=choice))
        f = np.random.default_rng(3).standard_normal((n, n, n, 64))
        ref = table.apply_grid(f, list1_fold=False)
        assert not table._grid_folds
        assert _rel(table.apply_grid(f), ref) < 1.0e-13
        assert bool(table._grid_folds) is (choice is True)


def test_true_raises_where_the_fold_is_not_available(
    fp64_queue, shared_table_cache, monkeypatch
) -> None:
    with pytest.raises(List1FoldUnsupportedError, match="enabled=False"):
        PDEConformingConfig(list1_fold=True, enabled=False)
    with pytest.raises(List1FoldUnsupportedError, match="orbit-resident"):
        PDEConformingConfig(
            list1_fold=True, backend="loopty-c", orbit_resident_tables=False
        )
    # "auto" accepts the same settings and does not fold.
    PDEConformingConfig(list1_fold="auto", enabled=False)
    PDEConformingConfig(list1_fold="auto", orbit_resident_tables=False)

    q = 4
    _pts, _w, _t, trav = _tree(fp64_queue, q, 2, 0)
    table = shared_table_cache(3, "Laplace", q, queue=fp64_queue)
    solver = _solver(fp64_queue, trav, q, table, precision="fp16", list1_fold=True)
    with pytest.raises(List1FoldUnsupportedError, match="fp16"):
        solver._pde_conforming_active()
    solver = _solver(fp64_queue, trav, q, table, precision="fp16", list1_fold="auto")
    assert solver._pde_conforming_active()
    assert not solver._pde_conforming_engine.uses_folded_list1

    # A tiny stream threshold forces streamed tables; "auto" leaves that alone.
    for choice, folds in (("auto", False), (True, True)):
        solver = _solver(
            fp64_queue, trav, q, table, list1_fold=choice, backend="loopty-c",
            list1_stream_threshold_bytes=1,
        )
        assert solver._pde_conforming_active()
        assert solver._pde_conforming_engine.uses_folded_list1 is folds

    monkeypatch.setattr(lf, "native_c_available", lambda: False)
    assert lf.folds_uniform_grid("auto", quad_order=8, n_boxes=512) is False
    with pytest.raises(List1FoldUnsupportedError, match="compiler"):
        lf.folds_uniform_grid(True, quad_order=8, n_boxes=512)


# }}}
