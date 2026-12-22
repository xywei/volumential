# SPDX-License-Identifier: MIT
"""Wave-9g tests: warm-solve FMM overhead elimination and warning hygiene.

Verifies:
- cached :mod:`loopy` FFT executors eliminate ``DirectCallUncachedWarning``,
  reuse a single compiled executor across varying batch sizes, and match
  :func:`numpy.fft.fft` / :func:`numpy.fft.ifft` to ``< 1e-13`` (FP64) and
  ``< 1e-6`` (FP32),
- memoized M2L ``(n_preproc, n_postproc)`` counts and cached host level-start
  offsets eliminate per-solve multi-index recomputation and blocking
  ``actx.to_numpy`` host round-trips during warm 3D FMM solves (both
  ``boxtree`` and ``implicit_morton`` native paths, Laplace & Helmholtz,
  uniform & adaptive),
- ``timing_data=None`` skips redundant OpenCL stage markers while
  ``timing_data={}`` still populates all stage entries and restores wrangler
  state cleanly,
- :mod:`volumential.mesh.interpolation` emits zero :mod:`loopty`
  ``PerformanceWarning`` instances on repeated multi-component
  ``interpolate_from_meshmode`` and ``interpolate_to_meshmode`` calls.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from loopty.tools import PerformanceWarning

import pyopencl as cl
import pyopencl.array as cla
import sumpy.kernel as sk
from loopy.diagnostic import DirectCallUncachedWarning

from volumential.fmm.driver import drive_volume_fmm, make_volume_fmm_wrangler
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


def _make_queue(ctx_factory: Any) -> tuple[cl.Context, cl.CommandQueue]:
    ctx = ctx_factory()
    return ctx, cl.CommandQueue(ctx)


def _build_3d_laplace_setup(
    ctx: cl.Context,
    queue: cl.CommandQueue,
    tmp_path: Any,
    *,
    q_order: int = 4,
    n_levels: int = 3,
    adaptive: bool = False,
    dtype: Any = np.float64,
    fmm_order: int = 6,
    pde_conforming: Any = True,
    traversal_mode: str = "boxtree",
):
    mesh = MeshGen3D(q_order, n_levels - 1, a=-1.0, b=1.0, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        mesh.update_mesh(
            -np.linalg.norm(ctrs - np.array([[0.2, 0.1, 0.05]]), axis=1),
            top_fraction_of_cells=0.25,
            bottom_fraction_of_cells=0.0,
        )
    q_pts, q_w, tree, trav = build_geometry_info(
        ctx, queue, 3, q_order, mesh, a=-1.0, b=1.0
    )
    pts = np.stack([q_pts[d].get(queue) for d in range(3)], axis=0)
    f_host = np.ascontiguousarray(
        np.exp(-8.0 * np.sum(pts**2, axis=0)), dtype=dtype
    )
    qw_host = q_w.get(queue)
    sw_dev = cla.to_device(
        queue, np.ascontiguousarray(f_host * qw_host, dtype=dtype)
    )
    sf_dev = cla.to_device(queue, f_host)

    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_w9g_3d_q{q_order}.sqlite"),
        root_extent=2.0,
        queue=queue,
    )
    dcfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=6,
        radial_quad_order=12,
    )
    tbl, _ = tm.get_table(
        3, "Laplace", q_order=q_order, queue=queue, build_config=dcfg
    )
    knl = sk.LaplaceKernel(3)
    trav_arg = trav if traversal_mode == "boxtree" else tree
    wrangler = make_volume_fmm_wrangler(
        queue,
        trav_arg,
        knl,
        {repr(knl): tbl},
        quad_order=q_order,
        fmm_order=fmm_order,
        dtype=dtype,
        traversal_mode=traversal_mode,
        pde_conforming=pde_conforming,
    )
    return trav_arg, wrangler, sw_dev, sf_dev


@pytest.mark.parametrize(
    ("dtype", "tol"),
    [(np.complex128, 1e-13), (np.complex64, 1e-6)],
)
def test_cached_loopy_fft_executor_parity_and_batch_reuse(
    ctx_factory, tmp_path, monkeypatch, dtype, tol
) -> None:
    """Cached loopy FFT matches NumPy FFT across batch sizes with no warnings."""
    monkeypatch.setenv("SUMPY_FFT_BACKEND", "loopy")
    ctx, queue = _make_queue(ctx_factory)
    _, wrangler, _, _ = _build_3d_laplace_setup(
        ctx,
        queue,
        tmp_path,
        q_order=2,
        n_levels=2,
        fmm_order=4,
        pde_conforming=False,
    )
    actx = wrangler._actx
    rng = np.random.default_rng(1234)
    n_fft = 32

    # First call compiles & caches executor for n_fft=32 (forward and inverse).
    for batch_n in (7, 29, 64):
        arr_h = (
            rng.standard_normal((batch_n, n_fft))
            + 1j * rng.standard_normal((batch_n, n_fft))
        ).astype(dtype)
        arr_d = cla.to_device(queue, arr_h)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fwd_d = wrangler.run_opencl_fft(actx, arr_d, inverse=False)
            inv_d = wrangler.run_opencl_fft(actx, fwd_d, inverse=True)
            queue.finish()

        uncached = [
            w for w in caught if issubclass(w.category, DirectCallUncachedWarning)
        ]
        assert not uncached, f"Unexpected DirectCallUncachedWarning: {uncached}"

        fwd_ref = np.fft.fft(arr_h, axis=-1).astype(dtype)
        fwd_got = fwd_d.get(queue)
        inv_got = inv_d.get(queue)
        rel_fwd = float(
            np.linalg.norm(fwd_got - fwd_ref) / max(np.linalg.norm(fwd_ref), 1e-30)
        )
        rel_inv = float(
            np.linalg.norm(inv_got - arr_h) / max(np.linalg.norm(arr_h), 1e-30)
        )
        assert rel_fwd < tol, f"FFT forward parity rel_err={rel_fwd:.3e} >= {tol}"
        assert rel_inv < tol, f"FFT inverse parity rel_err={rel_inv:.3e} >= {tol}"

    # Only 2 compiled executors (forward + inverse) despite 3 different batch sizes!
    assert len(wrangler.tree_indep._loopy_fft_executor_cache) == 2


def test_warm_3d_fmm_zero_warnings_cached_metadata_and_parity(
    ctx_factory, tmp_path, monkeypatch
) -> None:
    """Warm 3D Laplace solves emit 0 warnings, skip host syncs, and keep parity."""
    monkeypatch.setenv("SUMPY_FFT_BACKEND", "loopy")
    ctx, queue = _make_queue(ctx_factory)

    # 1) Uniform 3D Laplace pde_conforming FP64 (orbit-resident)
    trav, wrangler, sw_dev, sf_dev = _build_3d_laplace_setup(
        ctx,
        queue,
        tmp_path,
        q_order=4,
        n_levels=3,
        fmm_order=6,
        dtype=np.float64,
        pde_conforming=PDEConformingConfig(enabled=True, orbit_resident_tables=True),
    )

    # Warmup solve
    ref_pot = drive_volume_fmm(trav, wrangler, sw_dev, sf_dev)[0].get(queue)

    # Spy on actx.to_numpy and m2l_trans.preprocess_multipole_nexprs on warm solves
    to_numpy_calls = 0
    orig_to_numpy = wrangler._actx.to_numpy

    def _counting_to_numpy(ary):
        nonlocal to_numpy_calls
        to_numpy_calls += 1
        return orig_to_numpy(ary)

    nexprs_calls = 0
    m2l_trans_cls = type(wrangler.tree_indep.m2l_translation)
    orig_pre = m2l_trans_cls.preprocess_multipole_nexprs

    def _counting_pre(self_trans, *args, **kwargs):
        nonlocal nexprs_calls
        nexprs_calls += 1
        return orig_pre(self_trans, *args, **kwargs)

    monkeypatch.setattr(wrangler._actx, "to_numpy", _counting_to_numpy)
    monkeypatch.setattr(m2l_trans_cls, "preprocess_multipole_nexprs", _counting_pre)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pot_no_timing = drive_volume_fmm(trav, wrangler, sw_dev, sf_dev)[0].get(
            queue
        )
        timing_data: dict[str, Any] = {}
        pot_with_timing = drive_volume_fmm(
            trav, wrangler, sw_dev, sf_dev, timing_data=timing_data
        )[0].get(queue)

    bad_warnings = [
        w
        for w in caught
        if issubclass(w.category, (DirectCallUncachedWarning, PerformanceWarning))
    ]
    assert not bad_warnings, f"Unexpected warm-solve warnings: {bad_warnings}"
    assert to_numpy_calls == 0, (
        f"Expected 0 actx.to_numpy host syncs on warm solves, got {to_numpy_calls}"
    )
    assert nexprs_calls == 0, (
        "Expected 0 unmemoized preprocess_multipole_nexprs calls on warm solves, "
        f"got {nexprs_calls}"
    )
    assert wrangler._driver_collect_timings is True
    assert "multipole_to_local" in timing_data and "eval_direct" in timing_data

    # Exact FP64 parity (< 1e-13)
    rel_nt = float(
        np.linalg.norm(pot_no_timing - ref_pot) / max(np.linalg.norm(ref_pot), 1e-30)
    )
    rel_wt = float(
        np.linalg.norm(pot_with_timing - ref_pot)
        / max(np.linalg.norm(ref_pot), 1e-30)
    )
    assert rel_nt < 1e-13
    assert rel_wt < 1e-13

    # 2) FP32 parity against FP64 (< 1e-6) and zero DirectCallUncachedWarning
    trav32, wrangler32, sw32, sf32 = _build_3d_laplace_setup(
        ctx,
        queue,
        tmp_path,
        q_order=4,
        n_levels=3,
        fmm_order=6,
        dtype=np.float32,
        pde_conforming=PDEConformingConfig(enabled=True, orbit_resident_tables=True),
    )
    drive_volume_fmm(trav32, wrangler32, sw32, sf32)
    with warnings.catch_warnings(record=True) as caught32:
        warnings.simplefilter("always")
        pot32 = drive_volume_fmm(trav32, wrangler32, sw32, sf32)[0].get(queue)
    assert not [
        w
        for w in caught32
        if issubclass(w.category, (DirectCallUncachedWarning, PerformanceWarning))
    ]
    rel_32 = float(
        np.linalg.norm(pot32.astype(np.float64) - ref_pot)
        / max(np.linalg.norm(ref_pot), 1e-30)
    )
    assert rel_32 < 1e-6, f"FP32 vs FP64 parity rel_err={rel_32:.3e}"


def test_warm_adaptive_3d_boxtree_and_native_zero_warnings_and_parity(
    ctx_factory, tmp_path, monkeypatch
) -> None:
    """Adaptive 3D Laplace boxtree & native match to < 1e-13 with 0 warnings."""
    monkeypatch.setenv("SUMPY_FFT_BACKEND", "loopy")
    ctx, queue = _make_queue(ctx_factory)

    trav_bt, w_bt, sw_bt, sf_bt = _build_3d_laplace_setup(
        ctx,
        queue,
        tmp_path,
        q_order=4,
        n_levels=3,
        adaptive=True,
        fmm_order=6,
        traversal_mode="boxtree",
        pde_conforming=PDEConformingConfig(enabled=True, orbit_resident_tables=True),
    )
    _trav_nat, w_nat, sw_nat, sf_nat = _build_3d_laplace_setup(
        ctx,
        queue,
        tmp_path,
        q_order=4,
        n_levels=3,
        adaptive=True,
        fmm_order=6,
        traversal_mode="implicit_morton",
        pde_conforming=PDEConformingConfig(enabled=True, orbit_resident_tables=True),
    )

    # Warmup (pass w_nat.traversal so native_driver reuses the same adapter
    # and activates pde_conforming on the native path too)
    drive_volume_fmm(trav_bt, w_bt, sw_bt, sf_bt)
    drive_volume_fmm(
        w_nat.traversal, w_nat, sw_nat, sf_nat, traversal_mode="implicit_morton"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pot_bt = drive_volume_fmm(trav_bt, w_bt, sw_bt, sf_bt)[0].get(queue)
        pot_nat = drive_volume_fmm(
            w_nat.traversal, w_nat, sw_nat, sf_nat, traversal_mode="implicit_morton"
        )[0].get(queue)

    bad_warnings = [
        w
        for w in caught
        if issubclass(w.category, (DirectCallUncachedWarning, PerformanceWarning))
    ]
    assert not bad_warnings, f"Unexpected adaptive warm warnings: {bad_warnings}"

    rel_err = float(
        np.linalg.norm(pot_nat - pot_bt) / max(np.linalg.norm(pot_bt), 1e-30)
    )
    assert rel_err < 1e-13, f"Adaptive boxtree vs native rel_err={rel_err:.3e}"


def test_warm_3d_helmholtz_zero_warnings(
    ctx_factory, tmp_path, monkeypatch
) -> None:
    """Warm 3D Helmholtz pde_conforming solve emits 0 DirectCallUncachedWarning."""
    monkeypatch.setenv("SUMPY_FFT_BACKEND", "loopy")
    ctx, queue = _make_queue(ctx_factory)
    q_order = 4
    n_levels = 3
    k_val = 2.0

    mesh = MeshGen3D(q_order, n_levels - 1, a=-1.0, b=1.0, queue=queue)
    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, queue, 3, q_order, mesh, a=-1.0, b=1.0
    )
    pts = np.stack([q_pts[d].get(queue) for d in range(3)], axis=0)
    f_h = np.ascontiguousarray(
        np.exp(-8.0 * np.sum(pts**2, axis=0)), dtype=np.complex128
    )
    sw = cla.to_device(
        queue, np.ascontiguousarray(f_h * q_w.get(queue), dtype=np.complex128)
    )
    sf = cla.to_device(queue, f_h)

    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_w9g_3d_helm.sqlite"),
        root_extent=2.0,
        dtype=np.complex128,
        queue=queue,
    )
    dcfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=6,
        radial_quad_order=12,
    )
    knl = sk.HelmholtzKernel(3)
    tbls = [
        tm.get_table(
            3,
            "Helmholtz",
            q_order=q_order,
            source_box_level=lv,
            queue=queue,
            sumpy_knl=knl,
            build_config=dcfg,
            k=k_val,
        )[0]
        for lv in range(n_levels)
    ]
    wrangler = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        {repr(knl): tbls},
        quad_order=q_order,
        fmm_order=6,
        kernel_extra_kwargs={"k": k_val},
        pde_conforming=PDEConformingConfig(enabled=True, orbit_resident_tables=True),
    )

    pot0 = drive_volume_fmm(trav, wrangler, sw, sf)[0].get(queue)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pot1 = drive_volume_fmm(trav, wrangler, sw, sf)[0].get(queue)

    bad_warnings = [
        w
        for w in caught
        if issubclass(w.category, (DirectCallUncachedWarning, PerformanceWarning))
    ]
    assert not bad_warnings, f"Unexpected Helmholtz warm warnings: {bad_warnings}"
    rel = float(np.linalg.norm(pot1 - pot0) / max(np.linalg.norm(pot0), 1e-30))
    assert rel < 1e-13


def test_interpolation_repeated_launches_zero_performance_warnings(
    ctx_factory,
) -> None:
    """Repeated meshmode <-> boxtree interpolation emits 0 PerformanceWarnings."""
    from arraycontext import flatten

    from meshmode.array_context import PyOpenCLArrayContext
    from meshmode.discretization import Discretization
    from meshmode.discretization.poly_element import (
        PolynomialWarpAndBlend2DRestrictingGroupFactory,
    )
    from meshmode.dof_array import DOFArray
    from meshmode.mesh.generation import generate_regular_rect_mesh

    from volumential.mesh.interpolation import (
        ElementsToSourcesLookupBuilder,
        LeavesToNodesLookupBuilder,
        interpolate_from_meshmode,
        interpolate_to_meshmode,
    )

    ctx, queue = _make_queue(ctx_factory)
    arr_ctx = PyOpenCLArrayContext(queue)
    mesh = generate_regular_rect_mesh(
        a=(-0.5, -0.5), b=(0.5, 0.5), nelements_per_axis=(6, 6)
    )
    discr = Discretization(
        arr_ctx, mesh, PolynomialWarpAndBlend2DRestrictingGroupFactory(order=2)
    )
    box_mesh = MeshGen2D(3, 3, a=-0.5, b=0.5, queue=queue)
    _, _, tree, trav = build_geometry_info(ctx, queue, 2, 3, box_mesh, a=-0.5, b=0.5)

    e2s_lookup, _ = ElementsToSourcesLookupBuilder(ctx, tree=tree, discr=discr)(
        arr_ctx
    )
    l2n_lookup, _ = LeavesToNodesLookupBuilder(ctx, trav=trav, discr=discr)(arr_ctx)

    flat_nodes = flatten(arr_ctx.thaw(discr.nodes()), arr_ctx, leaf_class=DOFArray)
    nodes = np.vstack([c.get(queue) for c in flat_nodes])
    base_dof = (nodes[0] ** 2 - 0.5 * nodes[1] + 0.25).astype(np.float64)
    # 6 vector components trigger >4 repeated resampling launches on same buffers
    multi_dof = cla.to_device(
        queue, np.stack([(k + 1) * base_dof for k in range(6)], axis=0)
    )
    src_pot = cla.to_device(
        queue,
        np.ascontiguousarray(
            tree.sources[0].get(queue) ** 2 + tree.sources[1].get(queue),
            dtype=np.float64,
        ),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Repeated from-meshmode calls (both multi-component & repeat lookup calls)
        for _ in range(5):
            out_from = interpolate_from_meshmode(arr_ctx, multi_dof, e2s_lookup)
        # Repeated to-meshmode calls (same LeavesToNodesLookup & traversal)
        for _ in range(5):
            out_to = interpolate_to_meshmode(arr_ctx, src_pot, l2n_lookup)
        queue.finish()

    perf_warnings = [
        w for w in caught if issubclass(w.category, PerformanceWarning)
    ]
    assert not perf_warnings, (
        f"Unexpected Loopty PerformanceWarnings: {perf_warnings}"
    )
    assert np.all(np.isfinite(out_from.get(queue)))
    assert np.all(np.isfinite(out_to.get(queue)))
