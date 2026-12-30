"""FFT M2L with a Sumpy that may use real-to-complex transforms."""

from __future__ import annotations

import gc
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _opencl_test_utils import create_fp64_context_or_skip
from test_wave9c_native_fmm import (
    _build_mesh,
    _make_sumpy_point_wrangler,
    _rel_l2,
    _smooth_density,
)

import boxtree.fmm
import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.m2l as m2l_mod
import sumpy.expansion.multipole as sem
import sumpy.kernel as sk
from sumpy.array_context import PyOpenCLArrayContext

from volumential.fmm import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    build_native_fmm_plan,
    drive_native_fmm,
)
from volumential.fmm.native_driver import drive_native_fmm_batch
from volumential.mesh.meshgen import MeshGen2D, build_geometry_info


@lru_cache(maxsize=1)
def _cl_ctx_queue() -> tuple[cl.Context, cl.CommandQueue]:
    """Create a module-shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


@pytest.fixture(scope="module", autouse=True)
def _clear_real_fft_cl_cache():
    """Release the module-shared OpenCL context/queue on teardown."""
    yield
    _cl_ctx_queue.cache_clear()
    gc.collect()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_wrangler_fft_m2l_stays_complex(monkeypatch, dtype) -> None:
    """FFT M2L buffers are complex even where Sumpy would use real FFTs.

    Newer Sumpy uses real-to-complex transforms for real data when the FFT
    backend is VkFFT, and passes the inverse's output length.  Only the choice
    of backend is forced here, no VkFFT kernel runs, so this covers machines
    where Sumpy would fall back to its loopy FFT.
    """
    ctx, queue = _cl_ctx_queue()
    knl = sk.LaplaceKernel(2)
    mesh = MeshGen2D(2, 3, a=-1.0, b=1.0, queue=queue)
    _, _, _, trav = build_geometry_info(ctx, queue, 2, 2, mesh, a=-1.0, b=1.0)
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(knl, o)
        ),
        local_expansion_factory=lambda o: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                knl,
                o,
                m2l_translation_override=m2l_mod.VolumeTaylorM2LWithFFT(),
            )
        ),
        target_kernels=[knl],
        queue=queue,
    )
    stub_tbl = SimpleNamespace(
        source_box_extent=1.0,
        quad_order=2,
        dim=2,
        is_built=True,
        q_points=np.zeros((4, 2)),
        data=np.zeros((1, 1, 1)),
    )
    with monkeypatch.context() as patch:
        patch.setenv("SUMPY_FFT_BACKEND", "pyvkfft")
        w = FPNDSumpyExpansionWrangler(
            tree_indep=ti,
            queue=queue,
            traversal=trav,
            dtype=dtype,
            fmm_level_to_order=lambda _k, _ka, _t, _lev: 4,
            near_field_table={repr(knl): [stub_tbl]},
            quad_order=2,
            pde_conforming=False,
        )
    cdtype = np.result_type(dtype, np.complex64)
    assert not getattr(w, "m2l_use_real_fft", False)
    assert w.preprocessed_mpole_dtype == cdtype

    # The inverse accepts Sumpy's output length, which a complex transform
    # cannot change.
    n = 12
    monkeypatch.setenv("SUMPY_FFT_BACKEND", "loopy")
    rng = np.random.default_rng(12)
    ref = (rng.random((3, n)) + 1j * rng.random((3, n))).astype(cdtype)
    spectrum = w.run_opencl_fft(w._actx, cla.to_device(queue, ref))
    got = w.run_opencl_fft(w._actx, spectrum, inverse=True, n=n)
    tol = 1e-5 if cdtype == np.complex64 else 1e-13
    assert np.linalg.norm(got.get(queue) - ref) < tol * np.linalg.norm(ref)
    with pytest.raises(ValueError, match="cannot return length"):
        w.run_opencl_fft(w._actx, spectrum, inverse=True, n=2 * n)



@pytest.mark.parametrize("kernel_kind", ["laplace", "helmholtz"])
@pytest.mark.parametrize(
    ("chunk_boxes", "work_bytes"), [(1 << 20, None), (1 << 20, 1), (8, None)]
)
def test_native_m2l_buffers_match_sumpy_fft(
    kernel_kind: str, chunk_boxes: int, work_bytes: int | None
) -> None:
    """Native M2L on a raw Sumpy wrangler agrees for whole levels and chunks.

    Sumpy decides whether real data go through real-to-complex FFTs; the
    driver allocates the work arrays, in each of its three paths and in the
    batched driver.
    """
    ctx, queue = _cl_ctx_queue()
    dim, q = 2, 2
    mesh = _build_mesh(queue, dim=dim, q=q, level=4, adaptive=False)
    q_pts, q_w, tree, bt_trav = build_geometry_info(
        ctx, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    is_helm = kernel_kind == "helmholtz"
    knl = sk.HelmholtzKernel(dim) if is_helm else sk.LaplaceKernel(dim)
    dtype = np.complex128 if is_helm else np.float64
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    f_np = _smooth_density(dim, pts_np, complex_val=is_helm)
    weights = cla.to_device(
        queue, np.ascontiguousarray(f_np * q_w.get(queue), dtype=dtype)
    )
    kwargs: dict[str, Any] = {
        "order": 6,
        "dtype": dtype,
        "kernel_extra_kwargs": {"k": 1.5} if is_helm else {},
    }

    ref = boxtree.fmm.drive_fmm(
        PyOpenCLArrayContext(queue),
        _make_sumpy_point_wrangler(queue, bt_trav, knl, **kwargs),
        [weights],
    )
    plan = build_native_fmm_plan(
        tree,
        traversal_mode="implicit_morton",
        queue=queue,
        m2l_chunk_boxes=chunk_boxes,
    )
    wrangler: Any = _make_sumpy_point_wrangler(
        queue,
        plan.traversal,
        knl,
        translation_classes_data=plan.build_translation_classes_data(queue=queue),
        **kwargs,
    )
    if work_bytes is not None:
        wrangler._resolve_m2l_max_work_bytes = lambda: work_bytes
    out = drive_native_fmm(
        plan, wrangler, weights, traversal_mode="implicit_morton"
    )
    ref_np = ref[0].get(queue)
    assert _rel_l2(out[0].get(queue), ref_np) < 1e-12

    batch = drive_native_fmm_batch(
        plan,
        wrangler,
        cla.to_device(queue, np.stack([weights.get(queue)] * 2)),
        traversal_mode="implicit_morton",
    ).get(queue)
    assert _rel_l2(batch, np.stack([ref_np, ref_np])) < 1e-12

