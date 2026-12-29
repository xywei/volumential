# SPDX-License-Identifier: MIT
"""Migration & regression tests for ``loopty >= 0.16.0`` adoption.

Verifies:
1. Zero :mod:`loopty` ``DeprecationWarning``s across all ``volumential``
   modules and dynamic runtime bridges.
2. Clean delegation of :mod:`volumential._runtime.native_c_backend` onto
   :mod:`loopty.backends.native_c` while preserving ``#400``'s
   :class:`OverflowError` guard on lossy ``int64 -> int32`` index narrowing
   and 64-bit ``Nat`` stride kwargs.
3. Persistent Tier-4 ``Kernel.compile_c()`` startup-cache hits across
   Layer-0, ``dmk``, ``taylor_m2l``, ``exp_m2l``, and ``unified_boxcode``.
4. High-precision :func:`loopty.perf.tools.check_rounding` and recurrence
   :func:`loopty.derive.growth` numerical audits on production kernels.
"""

from __future__ import annotations

import gc
import subprocess
import sys
import weakref

import numpy as np
import pytest
from loopty import Arr, Fin, Ragged, Rows, dims, kernel
from loopty.backends import native_c as loopty_nc
from loopty.derive import growth
from loopty.perf.tools import check_rounding

from volumential._runtime import native_c_backend as ncb
from volumential._runtime.tensor_ops import contract_axis_kernel
from volumential.dmk import _native_c as dmk_nc
from volumential.dmk.ops import box_dmk_scaled_add_kernel
from volumential.fmm import _exp_m2l_native_c as exp_nc
from volumential.fmm._exp_m2l_native_c import exp_m2e_azimuthal_cpu_kernel
from volumential.fmm.taylor_m2l import _native_c as taylor_nc
from volumential.fmm.taylor_m2l._native_c import taylor_sparse_apply_cpu_kernel
from volumential.fmm.unified_boxcode import kernels as ub_kernels
from volumential.fmm.unified_boxcode.kernels import (
    unified_cheb_table_1d_kernel,
    unified_dense_gemm_kernel,
)


def test_zero_loopty_deprecation_warnings_across_package() -> None:
    """Importing every ``volumential`` module in a fresh process emits zero
    Loopty ``DeprecationWarning``s."""
    import loopty

    parts = tuple(int(p) for p in loopty.__version__.split(".")[:2])
    assert parts >= (0, 16), f"expected loopty>=0.16, got {loopty.__version__}"

    probe = """
import importlib
import pkgutil
import warnings

loopty_warnings = []
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", DeprecationWarning)
    import volumential
    for modinfo in pkgutil.walk_packages(
        volumential.__path__, prefix="volumential."
    ):
        importlib.import_module(modinfo.name)

    from volumential._runtime.out_of_core import _try_import_loopty_ooc
    from volumential._runtime.precision import _try_external_auto_precision
    from volumential._runtime.schedule import nat_size_handle
    from volumential._runtime.tensor_ops import contract_axis_kernel

    _try_import_loopty_ooc()
    _try_external_auto_precision(1e-6, has_fp16=False)
    _ = nat_size_handle(contract_axis_kernel, "n_in")

    for rec in caught:
        if "loopty" in str(rec.message):
            loopty_warnings.append(f"{rec.filename}:{rec.lineno}: {rec.message}")

if loopty_warnings:
    msg = "Unexpected loopty DeprecationWarnings:\\n" + "\\n".join(loopty_warnings)
    raise SystemExit(msg)
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_native_c_backend_delegates_to_loopty_and_guards_overflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """``native_c_backend`` delegates to ``loopty.backends.native_c`` safely."""
    assert ncb.CompilerCapabilities is loopty_nc.CompilerCapabilities
    assert ncb.HostScratchPool is loopty_nc.HostScratchPool
    assert ncb.NativeCUnavailableError is loopty_nc.NativeCUnavailableError

    if not ncb.native_c_available():
        pytest.skip("No C99 compiler available")

    monkeypatch.setenv("VOLUMENTIAL_NATIVE_C_CACHE_DIR", str(tmp_path))
    ncb.clear_native_c_cache(remove_disk=False)

    # 1. Verify delegation and 64-bit Nat stride kwargs on contract_axis
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 3, 5))
    mat = rng.standard_normal((2, 3))
    out = ncb.contract_axis_native_c(x, mat)
    np.testing.assert_allclose(
        out, np.einsum("oi,bir->bor", mat, x), rtol=1e-13, atol=1e-13
    )
    knl = ncb._contract_axis_native_c_kernel(
        x.dtype.str, mat.dtype.str, out.dtype.str, False, False, True
    )
    assert isinstance(knl._inner, loopty_nc.NativeCKernel)

    # 2. Verify #400 OverflowError guard on regular int64 -> int32 narrowing
    src = np.ones((1, 4), dtype=np.float64)
    bad_idx = np.array([[0, 1 << 31]], dtype=np.int64)
    with pytest.raises(OverflowError, match="int32"):
        ncb.gather_leaf_particles_native_c(src, bad_idx)

    # 3. Verify ragged Rows.offsets are natively 64-bit under loopty>=0.19.0
    #    (no int32 narrowing overflow) and Rows.values still guard int64 -> int32.
    n_rows, n_vals = dims("n_rows_ov n_vals_ov")
    rag = Ragged("rag_ov")

    @kernel
    def _ragged_sum(
        idx: Arr[Fin[n_rows], rag, Fin[n_vals]],  # pyright: ignore[reportInvalidTypeForm]
        vals: Arr[Fin[n_vals], np.float64],  # pyright: ignore[reportInvalidTypeForm]
        out: Arr[Fin[n_rows], np.float64],  # pyright: ignore[reportInvalidTypeForm]
    ):
        for r in out.dom:
            out[r] = 0.0
            for j in idx.dom[r]:
                out[r] += vals[idx[r, j]]

    rk = ncb.compile_native_c_kernel(
        _ragged_sum, lambda s: s.parallel(_ragged_sum.r).with_host_isa()
    )
    off_params = [p for p in rk.c_params if p.name.startswith("off_")]
    assert off_params and all(p.dtype == np.dtype(np.int64) for p in off_params)
    bad_rows = Rows(
        values=np.array([0], dtype=np.int32),
        offsets=np.array([0, 1 << 31], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="offsets"):
        rk(
            idx=bad_rows,
            vals=np.ones(2, dtype=np.float64),
            out=np.zeros(1, dtype=np.float64),
        )
    bad_vals_rows = Rows(
        values=np.array([1 << 31], dtype=np.int64),
        offsets=np.array([0, 1], dtype=np.int64),
    )
    with pytest.raises(OverflowError, match="int32"):
        rk(
            idx=bad_vals_rows,
            vals=np.ones(2, dtype=np.float64),
            out=np.zeros(1, dtype=np.float64),
        )


@pytest.mark.skipif(not ncb.native_c_available(), reason="No C99 compiler available")
def test_compile_c_startup_cache_hits_across_solvers(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Tier-4 ``Kernel.compile_c()`` cache loads warm kernels across solvers."""
    monkeypatch.setenv("VOLUMENTIAL_NATIVE_C_CACHE_DIR", str(tmp_path))
    ncb.clear_native_c_cache(remove_disk=False)

    cases = [
        (
            "layer0.contract_axis",
            lambda: ncb._contract_axis_native_c_kernel(
                "<f8", "<f8", "<f8", False, False, True
            ),
            ncb._contract_axis_native_c_kernel,
        ),
        (
            "dmk.scaled_add",
            lambda: dmk_nc._scaled_add_knl("<f8"),
            dmk_nc._scaled_add_knl,
        ),
        (
            "taylor_m2l.sparse_apply",
            lambda: taylor_nc._sparse_apply_knl("<f8", False),
            taylor_nc._sparse_apply_knl,
        ),
        (
            "exp_m2l.m2e_az",
            lambda: exp_nc._exp_m2e_az_knl("<f8"),
            exp_nc._exp_m2e_az_knl,
        ),
        (
            "unified_boxcode.cheb_table_1d",
            lambda: ub_kernels.compile_cheb_table_c(4, "float64"),
            ub_kernels.compile_cheb_table_c,
        ),
    ]

    for label, builder, lru_fn in cases:
        lru_fn.cache_clear()
        ncb.clear_native_c_cache(remove_disk=False)
        k_cold = builder()
        assert k_cold.so_path.exists(), f"{label}: missing compiled .so"

        # Clear all in-memory caches while keeping the persistent disk cache.
        lru_fn.cache_clear()
        ncb.clear_native_c_cache(remove_disk=False)
        k_warm = builder()
        assert k_warm.startup.startswith("loaded:"), (
            f"{label}: expected Tier-4 startup cache hit, got {k_warm.startup!r}"
        )
        assert k_warm.so_path == k_cold.so_path


@pytest.mark.skipif(not ncb.native_c_available(), reason="No C99 compiler available")
def test_check_rounding_and_growth_audits_on_production_kernels() -> None:
    """High-precision ``check_rounding()`` & ``growth()`` numerical audits."""
    pytest.importorskip("mpmath")
    rng = np.random.default_rng(2026)

    # 1. Layer-0 contract_axis
    k_ca = contract_axis_kernel.specialize(
        T_x=np.float64,
        T_mat=np.float64,
        T_out=np.float64,
        take_real=False,
        accumulate=False,
    )
    r_ca = check_rounding(
        k_ca,
        {
            "n_in": 4,
            "n_out": 3,
            "inner": 3,
            "x": rng.standard_normal((2, 4, 3)),
            "mat": rng.standard_normal((3, 4)),
            "out": np.zeros((2, 3, 3), dtype=np.float64),
        },
        digits=30,
    )
    assert r_ca.unsettled == 0
    assert r_ca.worst is not None and r_ca.worst.error < 1e-13

    # 2. unified_boxcode Chebyshev 1D 3-term recurrence table + growth audit
    k_ch = unified_cheb_table_1d_kernel.specialize(T_val=np.float64, q_ord=6)
    ch_inputs = {
        "pts_ax": np.linspace(-0.45, 0.45, 5, dtype=np.float64),
        "box_c_ax": np.array([0.0], dtype=np.float64),
        "pt_box": np.zeros(5, dtype=np.int32),
        "inv_half_h": 2.0,
        "one": 1.0,
        "two": 2.0,
        "t_out": np.zeros((5, 6), dtype=np.float64),
    }
    r_ch = check_rounding(k_ch, ch_inputs, digits=30)
    assert r_ch.unsettled == 0
    assert r_ch.worst is not None and r_ch.worst.error < 1e-13
    g_ch = growth(k_ch, at=ch_inputs)
    assert g_ch.lost_digits < 2.0, f"Chebyshev recurrence lost {g_ch.lost_digits}"

    # 3. taylor_m2l sparse apply
    k_sp = taylor_sparse_apply_cpu_kernel.specialize(
        T_val_c=np.float64,
        T_mat_c=np.float64,
        T_out_c=np.float64,
        accumulate=False,
    )
    r_sp = check_rounding(
        k_sp,
        {
            "inp": rng.standard_normal((2, 5)),
            "w_val": rng.standard_normal((3, 4)),
            "w_col": rng.integers(0, 5, size=(3, 4), dtype=np.int32),
            "scale": 1.25,
            "out": np.zeros((2, 4), dtype=np.float64),
        },
        digits=30,
    )
    assert r_sp.unsettled == 0
    assert r_sp.worst is not None and r_sp.worst.error < 1e-13

    # 4. exp_m2l azimuthal M2E
    k_az = exp_m2e_azimuthal_cpu_kernel.specialize(
        T_val_e=np.float64, T_mat_e=np.float64, T_out_e=np.float64
    )
    r_az = check_rounding(
        k_az,
        {
            "c_ring": rng.standard_normal((2, 2, 4)),
            "ring_of_mode": np.array([0, 0, 1, 1], dtype=np.int32),
            "az_re_t": rng.standard_normal((4, 4)),
            "az_im_t": rng.standard_normal((4, 4)),
            "w_re": np.zeros((2, 4), dtype=np.float64),
            "w_im": np.zeros((2, 4), dtype=np.float64),
        },
        digits=30,
    )
    assert r_az.unsettled == 0
    assert r_az.worst is not None and r_az.worst.error < 1e-13

    # 5. DMK scaled_add + growth audit
    k_sa = box_dmk_scaled_add_kernel.specialize(T_val=np.float64)
    sa_inputs = {
        "n_q": 4,
        "x_in": rng.standard_normal((2, 4)),
        "gamma0": rng.uniform(0.5, 2.0, size=(2,)),
        "u_out": rng.standard_normal((2, 4)),
    }
    r_sa = check_rounding(k_sa, sa_inputs, digits=30)
    assert r_sa.unsettled == 0
    assert r_sa.worst is not None and r_sa.worst.error < 1e-13
    g_sa = growth(k_sa, at=sa_inputs)
    assert g_sa.max_factor <= 1.0 + 1e-12

    # 6. unified_boxcode dense GEMM
    k_dg = unified_dense_gemm_kernel.specialize(T_val=np.float64)
    r_dg = check_rounding(
        k_dg,
        {
            "mat_a": rng.standard_normal((3, 5)),
            "mat_b": rng.standard_normal((5, 4)),
            "mat_c": np.zeros((3, 4), dtype=np.float64),
        },
        digits=30,
    )
    assert r_dg.unsettled == 0
    assert r_dg.worst is not None and r_dg.worst.error < 1e-13


def test_rsr_gpu_checking_once_cache_and_smem_occupancy_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``_rsr_gpu`` ``checking_once`` caching and GPU ``local_mem_size``."""
    from types import SimpleNamespace

    from volumential.fmm.taylor_m2l import _rsr_gpu
    from volumential.fmm.taylor_m2l.rsr_m2m import (
        resolve_m2m_mode,
        rsr_cyclic_gpu_local_mem_bytes,
    )

    # 1. Context-cached .compiled(ctx).checking_once() avoids repeat D2H checks
    class _FakeCtx:
        pass

    compile_calls: list[str] = []
    once_calls: list[str] = []

    class _FakeCompiled:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.once = False

        def checking_once(self) -> _FakeCompiled:
            once_calls.append(self.tag)
            clone = _FakeCompiled(self.tag)
            clone.once = True
            return clone

    class _FakeSched:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def compiled(self, _ctx) -> _FakeCompiled:
            compile_calls.append(self.tag)
            return _FakeCompiled(self.tag)

    monkeypatch.setattr(
        _rsr_gpu,
        "taylor_rsr_cyclic_m2m_gpu_schedule",
        lambda *_a, **_kw: _FakeSched("m2m"),
    )
    monkeypatch.setattr(
        _rsr_gpu,
        "taylor_rsr_cyclic_l2l_gpu_schedule",
        lambda *_a, **_kw: _FakeSched("l2l"),
    )

    ctx = _FakeCtx()
    fake_queue = SimpleNamespace(context=ctx)
    c1 = _rsr_gpu._get_compiled_rsr_gpu_kernel(
        fake_queue, "m2m", 10, 10, 10, np.dtype(np.float64), "gpu"
    )
    c2 = _rsr_gpu._get_compiled_rsr_gpu_kernel(
        fake_queue, "m2m", 10, 10, 10, np.dtype(np.float64), "gpu"
    )
    assert c1 is c2 and c1.once is True
    assert compile_calls == ["m2m"] and once_calls == ["m2m"]

    l1 = _rsr_gpu._get_compiled_rsr_gpu_kernel(
        fake_queue, "l2l", 10, 10, 10, np.dtype(np.float64), "gpu"
    )
    l2 = _rsr_gpu._get_compiled_rsr_gpu_kernel(
        fake_queue, "l2l", 10, 10, 10, np.dtype(np.float64), "gpu"
    )
    assert l1 is l2 and l1.once is True
    assert compile_calls == ["m2m", "l2l"] and once_calls == ["m2m", "l2l"]

    # 2. GPU-aware m2m_mode="auto" occupancy guard (smem <= local_mem_size // 2)
    #    CPU keeps p*=10 crossover unchanged.
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="laplace",
            max_order=10,
            device_kind="cpu",
        )
        == "rotate_shift_rotate"
    )
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="laplace",
            max_order=9,
            device_kind="cpu",
        )
        == "dense_wh"
    )

    # 48 KiB GPU: p=18 FP64 uses 37,544 B > 24,576 B -> auto picks dense_wh;
    # p=14 FP64 (23,400 B <= 24,576 B) and p=18 FP32 (18,772 B) fit cleanly.
    smem_p18_f64 = rsr_cyclic_gpu_local_mem_bytes(18, dtype=np.float64)
    smem_p14_f64 = rsr_cyclic_gpu_local_mem_bytes(14, dtype=np.float64)
    assert smem_p18_f64 > 49152 // 2
    assert smem_p14_f64 <= 49152 // 2
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="laplace",
            max_order=18,
            device_kind="gpu",
            local_mem_size=49152,
            work_dtype=np.float64,
        )
        == "dense_wh"
    )
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="laplace",
            max_order=14,
            device_kind="gpu",
            local_mem_size=49152,
            work_dtype=np.float64,
        )
        == "rotate_shift_rotate"
    )
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="laplace",
            max_order=18,
            device_kind="gpu",
            local_mem_size=49152,
            work_dtype=np.float32,
        )
        == "rotate_shift_rotate"
    )
    # Explicit override is always honored even on 48 KiB cards.
    assert (
        resolve_m2m_mode(
            "rotate_shift_rotate",
            basis_kind="legendre",
            dim=3,
            kernel_kind="laplace",
            max_order=18,
            device_kind="gpu",
            local_mem_size=49152,
            work_dtype=np.float64,
        )
        == "rotate_shift_rotate"
    )

    # Verify WeakKeyDictionary lifetime: releasing the caller's context lets
    # both the context and its cache entry be garbage-collected (no strong ref
    # loop through Compiled._ctx).
    class _RetainingCompiled:
        def __init__(self, inner_ctx: object) -> None:
            self._ctx = inner_ctx

        def checking_once(self) -> _RetainingCompiled:
            return self

    class _RetainingCtx:
        def __init__(self, int_ptr: int = 12345) -> None:
            self.int_ptr = int_ptr

        @classmethod
        def from_int_ptr(cls, ptr: int, *, retain: bool = True) -> _RetainingCtx:
            return cls(int_ptr=ptr)

    class _RetainingSched:
        def compiled(self, inner_ctx: object) -> _RetainingCompiled:
            return _RetainingCompiled(inner_ctx)

    monkeypatch.setattr(
        _rsr_gpu,
        "taylor_rsr_cyclic_m2m_gpu_schedule",
        lambda *_a, **_kw: _RetainingSched(),
    )
    gc_ctx = _RetainingCtx()
    gc_ref = weakref.ref(gc_ctx)
    gc_q = SimpleNamespace(context=gc_ctx)
    _ = _rsr_gpu._get_compiled_rsr_gpu_kernel(
        gc_q, "m2m", 4, 4, 4, np.dtype(np.float64), "cpu"
    )
    assert gc_ctx in _rsr_gpu._RSR_GPU_COMPILED_CACHE
    del gc_q, gc_ctx
    gc.collect()
    assert gc_ref() is None

    # >= 96 KiB GPU (e.g. 99 KiB / 101376 B) auto-selects Cyclic RSR at p=18 FP64.
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="laplace",
            max_order=18,
            device_kind="gpu",
            local_mem_size=101376,
            work_dtype=np.float64,
        )
        == "rotate_shift_rotate"
    )
    # Nonzero Yukawa/Helmholtz param_child pads order_mid: at p=14 FP64 on a
    # 48 KiB GPU, unpadded Laplace fits (23,400 B <= 24,576 B) whereas padded
    # Yukawa (pad=8 -> 52,584 B) falls back to dense_wh cleanly.
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="yukawa",
            max_order=14,
            device_kind="gpu",
            local_mem_size=49152,
            work_dtype=np.float64,
            param_child=8.0,
        )
        == "dense_wh"
    )
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="yukawa",
            max_order=14,
            device_kind="gpu",
            local_mem_size=49152,
            work_dtype=np.float64,
            param_child=0.0,
        )
        == "rotate_shift_rotate"
    )
