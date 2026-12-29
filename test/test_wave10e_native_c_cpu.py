# SPDX-License-Identifier: MIT
"""Tests for Wave-10e Loopty Native-C AVX-512 CPU backend (``backend='loopty-c'``).

Covers:
1. ISL obligation discharge (``0 REFUTED``) across Layer-0, DMK, and
   ``pde_conforming`` Native-C schedules.
2. Compiler discovery, cache reuse, zero temporary ``.c`` leaks, and clean
   :class:`NativeCUnavailableError` fallback when no compiler is found.
3. Layer-0 tensor contraction, box gather/scatter, and IEEE-754 FP16 parity.
4. 2D/3D uniform & adaptive ``vol_box_dmk`` parity against PoCL OpenCL CPU
   across ``fp64`` (``< 1e-13``), ``fp32`` (``< 1e-6``), and ``fp16_mixed``
   (``< 1e-3``), plus a zero-PoCL-launch proof on warm solves.
5. 2D/3D ``pde_conforming`` orbit-resident List 1 parity (FP64, FP32, SVD,
   FP16) against PoCL OpenCL CPU, plus a zero-PoCL-launch proof on warm apply.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import inspect
import sys

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import Schedule

import pyopencl.array as cla
from sumpy.kernel import LaplaceKernel

from volumential._runtime import native_c_backend as ncb
from volumential._runtime.native_c_backend import (
    NativeCUnavailableError,
    clear_native_c_cache,
    compile_native_c_schedule,
    contract_axis_native_c,
    contract_axis_native_c_schedule,
    gather_boxes_native_c,
    gather_unpack_fp16_boxes_native_c,
    native_c_available,
    native_c_cache_dir,
    normalize_cpu_backend,
    per_box_rescale_native_c,
    per_box_unscale_native_c,
    probe_c_compiler,
    scatter_boxes_native_c,
    tensor_contract_nd_native_c,
)
from volumential._runtime.precision import per_box_rescale_device
from volumential._runtime.tensor_ops import (
    gather_boxes_kernel,
    per_box_quantize_fp16_kernel,
    per_box_unpack_fp16_kernel,
    scatter_boxes_kernel,
)
from volumential.dmk import (
    LaplaceDMKKernel,
    YukawaDMKKernel,
    make_box_dmk_solver,
)
from volumential.dmk.fast_ops import (
    dmk_real_contract_last_cpu_kernel,
    dmk_real_contract_mid_cpu_kernel,
    p2pw_sym_ax0_prefold_cpu_kernel,
    p2pw_sym_ax21_fused_cpu_kernel,
    pw2p_sym_ax0_prefold_cpu_kernel,
    pw2p_sym_ax12_fused_cpu_kernel,
)
from volumential.dmk.ops import (
    box_dmk_csr_sog_axis_first_kernel,
    box_dmk_csr_sog_reduce_kernel,
    box_dmk_laplacian_3d_self_kernel,
    box_dmk_sog_reduce_kernel,
    box_dmk_sog_self_3d_fused_kernel,
    box_dmk_sog_sweep_first_kernel,
    pw_axis_shift_kernel,
    pw_axis_shift_symbol_kernel,
)
from volumential.fmm.pde_conforming import (
    PDEConformingConfig,
    kernels as pde_kernels,
)
from volumential.fmm.pde_conforming._native_c import (
    run_orbit_resident_list1_native_c,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info


pytestmark = pytest.mark.skipif(
    not native_c_available(),
    reason="No working C99 compiler available for backend='loopty-c'",
)


def _trim_native_c_memory() -> None:
    """Release cached Native-C/Loopy schedules and trim glibc heap arenas."""
    clear_native_c_cache(remove_disk=False)
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith(
            (
                "volumential._runtime.",
                "volumential.dmk.",
                "volumential.fmm.pde_conforming.",
            )
        ):
            continue
        for obj in vars(mod).values():
            if inspect.getattr_static(obj, "cache_clear", None) is not None:
                cache_clear = getattr(obj, "cache_clear", None)
                if callable(cache_clear):
                    with contextlib.suppress(Exception):
                        cache_clear()
    with contextlib.suppress(Exception):
        from loopy.tools import clear_in_mem_caches

        clear_in_mem_caches()
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(scope="module", autouse=True)
def _cleanup_native_c_caches_after_module():
    """Keep xdist worker RSS low after Wave-10e tests finish."""
    yield
    _trim_native_c_memory()


def _assert_zero_refuted(sched: Schedule) -> None:
    """Assert *sched* is buildable and has 0 REFUTED ISL facts."""
    ok, reason = sched.buildable
    assert ok, f"schedule not buildable: {reason}"
    refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
    assert not refuted, f"unexpected REFUTED facts: {refuted}"


def test_native_c_schedules_isl_discharged() -> None:
    """Verify 0 REFUTED ISL facts for Layer-0, DMK, and PDE-conforming schedules."""
    # Layer-0 tensor contractions & box ops
    for dt in (np.float64, np.float32, np.complex128):
        for acc in (False, True):
            _assert_zero_refuted(
                contract_axis_native_c_schedule(dt, dt, dt, accumulate=acc)
            )
    _assert_zero_refuted(
        contract_axis_native_c_schedule(
            np.complex128, np.complex128, np.float64, take_real=True
        )
    )
    kg = gather_boxes_kernel.specialize(T_any=np.float64)
    _assert_zero_refuted(
        Schedule(kg, target="c").parallel(kg.out.i).simd(kg.out.s).with_host_isa()
    )
    ks = scatter_boxes_kernel.specialize(T_any=np.float64, accumulate=True)
    _assert_zero_refuted(
        Schedule(ks, target="c").parallel(ks.i).simd(ks.s).with_host_isa()
    )
    _assert_zero_refuted(
        Schedule(per_box_quantize_fp16_kernel, target="c")
        .parallel(per_box_quantize_fp16_kernel.out_bits.b)
        .with_host_isa()
    )
    ku = per_box_unpack_fp16_kernel.specialize(accumulate=False)
    _assert_zero_refuted(Schedule(ku, target="c").parallel(ku.y.b).with_host_isa())
    kz = ncb.zero_u64_kernel
    _assert_zero_refuted(Schedule(kz, target="c").parallel(kz.out.i).with_host_isa())
    kgc = ncb.gather_channels_1d_kernel.specialize(T_gather=np.float64)
    _assert_zero_refuted(
        Schedule(kgc, target="c").parallel(kgc.out.i).with_host_isa()
    )

    # DMK symmetric PW, octant contractions, PW shift, SOG, Laplacian
    k_ax21 = p2pw_sym_ax21_fused_cpu_kernel.specialize(
        T_val=np.float64, n_p=8, n_pe=4, n_po=4, n_nh=6, n_full=11
    )
    _assert_zero_refuted(
        Schedule(k_ax21, target="c").parallel(k_ax21.b).with_host_isa()
    )
    k_ax0 = p2pw_sym_ax0_prefold_cpu_kernel.specialize(
        T_val=np.float64,
        T_cplx=np.complex128,
        n_p=8,
        n_pe=4,
        n_po=4,
        n_nh=6,
        n_full=11,
    )
    _assert_zero_refuted(
        Schedule(k_ax0, target="c").parallel(k_ax0.b).with_host_isa()
    )
    k_inv0 = pw2p_sym_ax0_prefold_cpu_kernel.specialize(
        T_val=np.float64,
        T_cplx=np.complex128,
        n_p=8,
        n_pe=4,
        n_po=4,
        n_nh=6,
        n_full=11,
    )
    _assert_zero_refuted(
        Schedule(k_inv0, target="c").parallel(k_inv0.b).with_host_isa()
    )
    k_inv12 = pw2p_sym_ax12_fused_cpu_kernel.specialize(
        T_val=np.float64, n_p=8, n_pe=4, n_po=4, n_nh=6, n_full=11, accumulate=False
    )
    _assert_zero_refuted(
        Schedule(k_inv12, target="c").parallel(k_inv12.b).with_host_isa()
    )

    km = dmk_real_contract_mid_cpu_kernel.specialize(T_val=np.float64)
    _assert_zero_refuted(
        Schedule(km, target="c")
        .expand_reduction(km.out, over=km.out.r)
        .parallel(km.out.b)
        .simd(km.out.r)
        .with_host_isa()
    )
    kl = dmk_real_contract_last_cpu_kernel.specialize(T_val=np.float64)
    _assert_zero_refuted(
        Schedule(kl, target="c")
        .expand_reduction(kl.out, over=kl.out.m)
        .parallel(kl.out.b)
        .simd(kl.out.m)
        .with_host_isa()
    )

    kpw = pw_axis_shift_kernel.specialize(
        T_src=np.complex128, T_shift=np.complex128, T_out=np.complex128
    )
    _assert_zero_refuted(
        Schedule(kpw, target="c").parallel(kpw.pw_out.b).with_host_isa()
    )
    kpws = pw_axis_shift_symbol_kernel.specialize(
        T_src=np.complex128,
        T_sym=np.float64,
        T_shift=np.complex128,
        T_out=np.complex128,
        accumulate=False,
    )
    _assert_zero_refuted(
        Schedule(kpws, target="c").parallel(kpws.pw_out.b).with_host_isa()
    )

    kself = box_dmk_sog_self_3d_fused_kernel.specialize(
        T_val=np.float64, q_ord=6, accumulate=False, transposed_a0=False
    )
    _assert_zero_refuted(
        Schedule(kself, target="c").parallel(kself.bt).with_host_isa()
    )
    ksf = box_dmk_sog_sweep_first_kernel.specialize(T_val=np.float64)
    _assert_zero_refuted(
        Schedule(ksf, target="c")
        .expand_reduction(ksf.x_out)
        .interchange(ksf.x_out.m, ksf.x_out.bt)
        .parallel(ksf.x_out.bt)
        .simd(ksf.x_out.r)
        .with_host_isa()
    )
    ksr = box_dmk_sog_reduce_kernel.specialize(T_val=np.float64, accumulate=False)
    _assert_zero_refuted(
        Schedule(ksr, target="c")
        .expand_reduction(ksr.x_out, over=ksr.x_out.i)
        .parallel(ksr.x_out.bt)
        .simd(ksr.x_out.i)
        .with_host_isa()
    )
    kcf = box_dmk_csr_sog_axis_first_kernel.specialize(T_val=np.float64)
    _assert_zero_refuted(
        Schedule(kcf, target="c")
        .expand_reduction(kcf.x_out)
        .interchange(kcf.x_out.m, kcf.x_out.p_idx)
        .parallel(kcf.x_out.p_idx)
        .simd(kcf.x_out.r)
        .with_host_isa()
    )
    kcr = box_dmk_csr_sog_reduce_kernel.specialize(
        T_val=np.float64, accumulate=False
    )
    _assert_zero_refuted(
        Schedule(kcr, target="c")
        .expand_reduction(kcr.x_out, over=kcr.x_out.ni)
        .parallel(kcr.x_out.bt)
        .simd(kcr.x_out.ni)
        .with_host_isa()
    )
    klap = box_dmk_laplacian_3d_self_kernel.specialize(T_val=np.float64)
    _assert_zero_refuted(
        Schedule(klap, target="c").parallel(klap.lap_out.bt).with_host_isa()
    )

    # PDE-conforming orbit List-1 kernels
    koc = pde_kernels.pde_orbit_list1_csr.specialize(T_val=np.float64)
    _assert_zero_refuted(
        Schedule(koc, target="c")
        .expand_reduction(koc.u_H)
        .parallel(koc.ti)
        .simd(koc.h)
        .with_host_isa()
    )
    kof = pde_kernels.pde_orbit_list1_flat.specialize(T_val=np.float32)
    _assert_zero_refuted(
        Schedule(kof, target="c")
        .expand_reduction(kof.u_H)
        .parallel(kof.b)
        .simd(kof.h)
        .with_host_isa()
    )
    kpm = pde_kernels.pde_parity_matvec.specialize(
        T_val=np.float64, T_out=np.float64, accumulate=True
    )
    _assert_zero_refuted(Schedule(kpm, target="c").parallel(kpm.b).with_host_isa())

    from volumential.fmm.pde_conforming import _native_c as pde_nc

    kpk = pde_nc.pde_orbit_pack_src_c.specialize(T_val_c=np.float64)
    _assert_zero_refuted(
        Schedule(kpk, target="c").parallel(kpk.x_packed.p).with_host_isa()
    )
    kgm = pde_nc.pde_orbit_gemm_scatter_c.specialize(
        T_val_c=np.float64, tile_b=6, tile_h=16
    )
    _assert_zero_refuted(
        Schedule(kgm, target="c")
        .parallel(kgm.g)
        .unroll(kgm.bi)
        .simd(kgm.lh)
        .with_host_isa()
    )
    ktl = pde_nc.pde_orbit_gemm_scatter_tail_c.specialize(T_val_c=np.float64)
    _assert_zero_refuted(Schedule(ktl, target="c").parallel(ktl.p).with_host_isa())
    gc.collect()


def test_backend_config_caching_and_unavailable_fallback(
    monkeypatch, tmp_path
) -> None:
    """Verify backend normalization, cache reuse, clean cache dir, and fallback."""
    assert normalize_cpu_backend(None) == "opencl"
    assert normalize_cpu_backend("opencl") == "opencl"
    assert normalize_cpu_backend("loopty-c") == "loopty-c"
    assert normalize_cpu_backend(None, use_native_c=True) == "loopty-c"
    assert normalize_cpu_backend("loopty-c", use_native_c=True) == "loopty-c"
    with pytest.raises(ValueError, match="unknown backend"):
        normalize_cpu_backend("invalid-backend")
    with pytest.raises(ValueError, match="conflicting options"):
        normalize_cpu_backend("opencl", use_native_c=True)

    cfg_default = PDEConformingConfig()
    assert cfg_default.effective_backend == "opencl"
    assert PDEConformingConfig(backend="loopty-c").effective_backend == "loopty-c"
    assert PDEConformingConfig(use_native_c=True).effective_backend == "loopty-c"

    # Dedicated cache dir: verify atomic .so creation, cache hit, no .c leaks
    monkeypatch.setenv("VOLUMENTIAL_NATIVE_C_CACHE_DIR", str(tmp_path))
    clear_native_c_cache(remove_disk=False)
    caps = probe_c_compiler()
    assert caps is not None
    assert native_c_cache_dir() == tmp_path

    sched = contract_axis_native_c_schedule(np.float64, np.float64, np.float64)
    k1 = compile_native_c_schedule(sched)
    k2 = compile_native_c_schedule(sched)
    assert k1 is k2
    assert k1.so_path.exists()
    assert "-O3" in k1.compile_flags
    assert list(tmp_path.glob("*.c")) == []

    # Simulate missing C compiler -> clean NativeCUnavailableError
    monkeypatch.setattr(ncb, "find_c_compiler", lambda _explicit=None: None)
    assert not native_c_available()
    with pytest.raises(NativeCUnavailableError):
        compile_native_c_schedule(sched)
    with pytest.raises(NativeCUnavailableError):
        PDEConformingConfig(backend="loopty-c")


def test_layer0_tensor_and_fp16_parity(fp64_queue) -> None:
    """Verify Layer-0 Native-C tensor contractions, gather/scatter, and FP16."""
    queue = fp64_queue
    rng = np.random.default_rng(123)

    # 3D separable FP64 & FP32
    for dt, tol in ((np.float64, 1e-13), (np.float32, 1e-5)):
        x = rng.standard_normal((12, 2, 5, 6, 7)).astype(dt)
        mats = [
            rng.standard_normal((6, 5)).astype(dt),
            rng.standard_normal((4, 6)).astype(dt),
            rng.standard_normal((8, 7)).astype(dt),
        ]
        y = tensor_contract_nd_native_c(x, mats)
        ref = np.einsum("ai,bj,ck,ndijk->ndabc", mats[0], mats[1], mats[2], x)
        rel = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
        assert rel < tol

        # Accumulate path
        base = rng.standard_normal(y.shape).astype(dt)
        acc = base.copy()
        tensor_contract_nd_native_c(x, mats, out=acc, accumulate=True)
        rel_acc = float(
            np.linalg.norm(acc - (base + ref)) / np.linalg.norm(base + ref)
        )
        assert rel_acc < tol

    # Complex -> real
    xc = rng.standard_normal((8, 1, 5, 5)) + 1j * rng.standard_normal((8, 1, 5, 5))
    mc = [
        rng.standard_normal((6, 5)) + 1j * rng.standard_normal((6, 5))
        for _ in range(2)
    ]
    yc = tensor_contract_nd_native_c(xc, mc, out_dtype=np.float64)
    refc = np.einsum("ai,bj,ndij->ndab", mc[0], mc[1], xc).real
    assert float(np.linalg.norm(yc - refc) / np.linalg.norm(refc)) < 1e-13

    # Empty size=0 edge case
    empty_out = contract_axis_native_c(
        np.empty((0, 4, 3), dtype=np.float64), np.eye(4, dtype=np.float64)
    )
    assert empty_out.shape == (0, 4, 3)

    # Gather / scatter boxes
    src_b = rng.standard_normal((16, 2, 8))
    idx = np.array([3, 7, 1, 12], dtype=np.int32)
    gathered = gather_boxes_native_c(src_b, idx)
    np.testing.assert_array_equal(gathered, src_b[idx])
    dst_b = np.zeros_like(src_b)
    scatter_boxes_native_c(gathered, idx, dst_b, accumulate=False)
    np.testing.assert_array_equal(dst_b[idx], gathered)

    # FP16 rescale/unscale & exact bit parity vs OpenCL per_box_rescale_device
    xf = (rng.standard_normal((24, 32)) * 1e3).astype(np.float32)
    bits_nc, sc_nc = per_box_rescale_native_c(xf)
    bits_cl_dev, sc_cl_dev, evt = per_box_rescale_device(
        queue, cla.to_device(queue, xf), transform="cpu"
    )
    evt.wait()
    np.testing.assert_array_equal(bits_nc, bits_cl_dev.get(queue=queue))
    np.testing.assert_array_equal(sc_nc, sc_cl_dev.get(queue=queue))
    xr = per_box_unscale_native_c(bits_nc, sc_nc)
    assert float(np.linalg.norm(xr - xf) / np.linalg.norm(xf)) < 1e-3

    # Fused gather + unpack FP16
    b3 = bits_nc.reshape(12, 2, 32)
    s2 = sc_nc.reshape(12, 2)
    sel = np.array([0, 5, 11], dtype=np.int32)
    gu = gather_unpack_fp16_boxes_native_c(b3, s2, sel)
    np.testing.assert_allclose(gu, xr.reshape(12, 2, 32)[sel], rtol=1e-6, atol=1e-6)


def test_vol_box_dmk_native_c_parity_and_zero_pocl_launches(
    fp64_queue,
    monkeypatch,
) -> None:
    """Verify 2D/3D uniform & adaptive vol_box_dmk parity and 0 OpenCL launches."""
    cases = [
        (2, 2, 4, False, "laplace", ("fp64", "fp32", "fp16_mixed")),
        (2, 2, 4, True, "laplace", ("fp64", "fp32")),
        (3, 2, 4, False, "laplace", ("fp64", "fp32", "fp16_mixed")),
        (3, 1, 4, True, "laplace", ("fp64",)),
        (3, 2, 4, False, "yukawa", ("fp64",)),
    ]
    queue = fp64_queue
    ctx = queue.context
    tols = {"fp64": 1e-13, "fp32": 1e-6, "fp16_mixed": 1e-3}

    try:
        for dim, level, q_ord, adaptive, kern_kind, precisions in cases:
            cls = MeshGen2D if dim == 2 else MeshGen3D
            mesh = cls(q_ord, level, a=-0.5, b=0.5, queue=queue)
            if adaptive:
                centers = mesh.get_cell_centers()
                dist = np.linalg.norm(centers, axis=1)
                mesh.update_mesh(
                    -dist, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
                )
            pts = mesh.get_q_points()
            r2 = np.sum(pts * pts, axis=1)
            f = np.exp(-30.0 * r2)
            _, _, tree, trav = build_geometry_info(
                ctx, queue, dim, q_ord, mesh, a=-0.5, b=0.5
            )
            knl = (
                LaplaceDMKKernel(dim)
                if kern_kind == "laplace"
                else YukawaDMKKernel(dim, lam=1.5)
            )
            eps = 1e-6 if dim == 2 else 1e-4

            for prec in precisions:
                tol = tols[prec]
                s_cl = make_box_dmk_solver(
                    queue,
                    tree,
                    knl,
                    trav=trav,
                    q_order=q_ord,
                    eps=eps,
                    precision=prec,
                    transform="cpu",
                )
                s_nc = make_box_dmk_solver(
                    queue,
                    tree,
                    knl,
                    trav=trav,
                    q_order=q_ord,
                    eps=eps,
                    precision=prec,
                    backend="loopty-c",
                )
                u_cl = np.asarray(s_cl.evaluate(f))
                # Warm once to populate host mirror cache, then verify 0 OpenCL
                u_nc = np.asarray(s_nc.evaluate(f))
                rel = float(np.linalg.norm(u_nc - u_cl) / np.linalg.norm(u_cl))
                assert rel < tol, (
                    f"{kern_kind} {dim}D adapt={adaptive} prec={prec}: rel={rel:.3e}"
                )

                if prec == "fp64":
                    launches = 0
                    orig_launch = Schedule.launch

                    def _counting_launch(
                        self_sched, *args, _orig=orig_launch, **kwargs
                    ):
                        nonlocal launches
                        launches += 1
                        return _orig(self_sched, *args, **kwargs)

                    monkeypatch.setattr(Schedule, "launch", _counting_launch)
                    try:
                        u_nc_warm = np.asarray(s_nc.evaluate(f))
                    finally:
                        monkeypatch.setattr(Schedule, "launch", orig_launch)
                    assert launches == 0, (
                        f"expected 0 PoCL/OpenCL kernel launches, saw {launches}"
                    )
                    np.testing.assert_allclose(
                        u_nc_warm, u_nc, rtol=1e-14, atol=1e-14
                    )
                del s_cl, s_nc
                gc.collect()
            del mesh, tree, trav
            gc.collect()
    finally:
        _trim_native_c_memory()


def test_pde_conforming_orbit_list1_native_c_parity_and_zero_pocl_launches(
    fp64_queue,
    monkeypatch,
) -> None:
    """Verify orbit-resident List 1 Native-C parity and 0 OpenCL launches."""
    try:
        from test_wave9d_pde_orbit_vram import _build_problem_fixture
    except ModuleNotFoundError:
        from test.test_wave9d_pde_orbit_vram import _build_problem_fixture

    cases = [
        (2, 4, np.float64, None, False, 1e-13),
        (3, 4, np.float64, None, False, 1e-13),
        (3, 4, np.float32, None, False, 1e-6),
        (3, 4, np.float64, 1e-6, False, 1e-13),
        (3, 4, np.float32, None, True, 1e-5),
    ]
    queue = fp64_queue
    try:
        for dim, q, dt, svd_tol, use_fp16, tol in cases:
            fix = _build_problem_fixture(
                queue,
                dim=dim,
                q=q,
                knl=LaplaceKernel(dim),
                out_dtype=dt,
                svd_tol=svd_tol,
                use_fp16_storage=use_fp16,
                n_tboxes=16,
            )
            orbit_plan = pde_kernels.build_pde_list1_orbit_plan(
                queue,
                fix["csr_starts"],
                fix["pair_sbox"],
                fix["pair_cids"],
                fix["pair_scale"],
                fix["orbit_tables"],
                tile_b=4,
            )
            src_dev = cla.to_device(queue, fix["src_l2"])
            u_cl_dev = cla.empty(
                queue,
                (fix["n_tboxes"] + orbit_plan.pad_rows, fix["n_tgt"]),
                dtype=dt,
            )
            evt = pde_kernels.run_orbit_resident_list1(
                queue,
                src_dev,
                fix["orbit_tables"],
                orbit_plan,
                u_cl_dev,
                transform="cpu",
            )
            evt.wait()
            u_cl = u_cl_dev[: fix["n_tboxes"]].get(queue=queue)

            # 1. Direct host Native-C path (zero OpenCL launches on warm apply)
            u_nc_full = np.empty(
                (fix["n_tboxes"] + orbit_plan.pad_rows, fix["n_tgt"]), dtype=dt
            )
            run_orbit_resident_list1_native_c(
                fix["src_l2"],
                fix["orbit_tables"],
                orbit_plan,
                u_nc_full,
                queue=queue,
            )
            u_nc = u_nc_full[: fix["n_tboxes"]]
            rel = float(np.linalg.norm(u_nc - u_cl) / np.linalg.norm(u_cl))
            assert rel < tol, (
                f"pde_orbit {dim}D q={q} dt={dt} svd={svd_tol} "
                f"fp16={use_fp16}: rel={rel:.3e}"
            )

            launches = 0
            orig_launch = Schedule.launch

            def _counting_launch(self_sched, *args, _orig=orig_launch, **kwargs):
                nonlocal launches
                launches += 1
                return _orig(self_sched, *args, **kwargs)

            monkeypatch.setattr(Schedule, "launch", _counting_launch)
            try:
                u_nc_warm = np.empty_like(u_nc_full)
                run_orbit_resident_list1_native_c(
                    fix["src_l2"],
                    fix["orbit_tables"],
                    orbit_plan,
                    u_nc_warm,
                    queue=queue,
                )
            finally:
                monkeypatch.setattr(Schedule, "launch", orig_launch)
            assert launches == 0, f"expected 0 PoCL/OpenCL launches, saw {launches}"
            np.testing.assert_allclose(
                u_nc_warm[: fix["n_tboxes"]], u_nc, rtol=1e-14, atol=1e-14
            )

            # 2. Wrapper opt-in wiring: run_orbit_resident_list1(..., backend=...)
            u_wrap_dev = cla.empty_like(u_cl_dev)
            evt_w = pde_kernels.run_orbit_resident_list1(
                queue,
                src_dev,
                fix["orbit_tables"],
                orbit_plan,
                u_wrap_dev,
                backend="loopty-c",
            )
            evt_w.wait()
            u_wrap = u_wrap_dev[: fix["n_tboxes"]].get(queue=queue)
            rel_w = float(np.linalg.norm(u_wrap - u_cl) / np.linalg.norm(u_cl))
            assert rel_w < tol
            del fix, orbit_plan, src_dev, u_cl_dev, u_wrap_dev
            gc.collect()
    finally:
        _trim_native_c_memory()
