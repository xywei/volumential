# SPDX-License-Identifier: MIT
"""Regression tests for dtype-aware GPU register tiling and 64-bit indexing.

Covers two GPU scaling bugs:
1. Bug A: FP64 / complex128 3D List-1 outer-product & tiled register-pressure
   spilling (enforcing a ``<= 64 B`` private accumulator budget for wide dtypes
   with 2-warp ``wg_h=64`` on discrete GPUs while preserving peak FP32/C64 tiles).
2. Bug B: Signed 32-bit addressing overflow at ``>= 2^31`` elements across
   List-1, PDE-conforming, DMK, and ``tensor_contract_nd`` (64-bit ``Nat``
   strides in OpenCL/CUDA/C codegen, 64-bit host index/CSR arithmetic, and
   zero-copy 64-bit OpenCL sub-buffer batch chunking in ``tensor_contract_nd``).
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, Schedule, decided_facts, emit_code
from loopty.perf.cost_model import analyze_schedule

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime import tensor_ops
from volumential.dmk import ops as dmk_ops
from volumential.fmm.pde_conforming import kernels as pde_kernels
from volumential.tables import list1 as list1_mod


def _make_queue() -> cl.CommandQueue:
    """Create a non-interactive PyOpenCL queue from the active test context."""
    ctx = cl.create_some_context(interactive=False)
    return cl.CommandQueue(ctx)


# {{{ Bug A: Dtype-aware GPU register-tile sizing (zero local-memory spills)


def test_bug_a_dtype_aware_register_tile_budgets() -> None:
    """FP64/complex128 cap at <=64 B acc while FP32/complex64 stay at peak."""
    fake_discrete = SimpleNamespace(
        device=SimpleNamespace(
            max_work_group_size=1024, max_work_item_sizes=(1024, 1024, 64)
        )
    )
    fake_igpu = SimpleNamespace(
        device=SimpleNamespace(
            max_work_group_size=256, max_work_item_sizes=(256, 256, 256)
        )
    )

    # FP64 at 3D q=8 (n_tgt=400, plan_tile_b=24): 4x2 = 8 doubles = 64 B, wg_h=64.
    for mode in ("resident", "stream"):
        p_f64 = pde_kernels._choose_gpu_outer_product_params(
            fake_discrete, 24, 400, np.dtype(np.float64), mode=mode
        )
        assert p_f64 == (4, 2, 64)
        assert p_f64[0] * p_f64[1] * 8 <= 64

        p_c128 = pde_kernels._choose_gpu_outer_product_params(
            fake_discrete, 12, 400, np.dtype(np.complex128), mode=mode
        )
        assert p_c128 == (2, 2, 64)
        assert p_c128[0] * p_c128[1] * 16 <= 64

        # Single precision stays on high-occupancy single-launch Wave-8g tiling.
        assert (
            pde_kernels._choose_gpu_outer_product_params(
                fake_discrete, 16, 400, np.dtype(np.float32), mode=mode
            )
            is None
        )
        assert (
            pde_kernels._choose_gpu_outer_product_params(
                fake_discrete, 8, 400, np.dtype(np.complex64), mode=mode
            )
            is None
        )

    # Smaller / integrated GPUs keep wg_h=32 with the same <=64 B accumulator budget.
    assert pde_kernels._choose_gpu_outer_product_params(
        fake_igpu, 8, 400, np.dtype(np.float64), mode="stream"
    ) == (4, 2, 32)
    assert pde_kernels._choose_gpu_outer_product_params(
        fake_igpu, 4, 400, np.dtype(np.complex128), mode="stream"
    ) == (2, 2, 32)

    # 1D tiled / SVD tile_b selector keeps <=64 B across all dtypes on discrete GPUs.
    assert (
        pde_kernels._choose_svd_tile_b(
            fake_discrete, "gpu", 16, np.dtype(np.float32), use_tiled=True
        )
        == 16
    )
    assert (
        pde_kernels._choose_svd_tile_b(
            fake_discrete, "gpu", 8, np.dtype(np.complex64), use_tiled=True
        )
        == 8
    )
    assert (
        pde_kernels._choose_svd_tile_b(
            fake_discrete, "gpu", 24, np.dtype(np.float64), use_tiled=True
        )
        == 8
    )
    assert (
        pde_kernels._choose_svd_tile_b(
            fake_discrete, "gpu", 12, np.dtype(np.complex128), use_tiled=True
        )
        == 4
    )

    # Streamed 1D register-tiled selector caps FP64/C128 at <=128 B accumulators.
    assert (
        pde_kernels._choose_gpu_stream_tile_b(
            fake_discrete, 400, np.dtype(np.float32)
        )
        == 16
    )
    assert (
        pde_kernels._choose_gpu_stream_tile_b(
            fake_discrete, 400, np.dtype(np.complex64)
        )
        == 12
    )
    assert (
        pde_kernels._choose_gpu_stream_tile_b(
            fake_discrete, 400, np.dtype(np.float64)
        )
        == 16
    )
    assert (
        pde_kernels._choose_gpu_stream_tile_b(
            fake_discrete, 400, np.dtype(np.complex128)
        )
        == 8
    )


@pytest.mark.parametrize(
    ("sched_fn", "args", "val_dtype", "expected_acc_elems"),
    [
        (
            pde_kernels.pde_compressed_list1_gpu_outer_schedule,
            (4, 2, 64),
            np.float64,
            8,
        ),
        (
            pde_kernels.pde_compressed_list1_gpu_outer_schedule,
            (2, 2, 64),
            np.complex128,
            4,
        ),
        (
            pde_kernels.pde_stream_case_list1_outer_gpu_schedule,
            (4, 2, 64),
            np.float64,
            8,
        ),
        (
            pde_kernels.pde_stream_case_list1_outer_gpu_schedule,
            (2, 2, 64),
            np.complex128,
            4,
        ),
        (pde_kernels.pde_orbit_list1_outer_gpu_schedule, (4, 2, 64), np.float64, 8),
        (
            pde_kernels.pde_orbit_list1_outer_gpu_schedule,
            (2, 2, 64),
            np.complex128,
            4,
        ),
        (
            pde_kernels.pde_orbit_list1_batch_outer_gpu_schedule,
            (4, 2, 64),
            np.float64,
            8,
        ),
        (
            pde_kernels.pde_orbit_list1_batch_outer_gpu_schedule,
            (2, 2, 64),
            np.complex128,
            4,
        ),
    ],
)
def test_bug_a_bounded_register_pressure_and_isl_discharge(
    sched_fn, args: tuple[int, int, int], val_dtype: type, expected_acc_elems: int
) -> None:
    """Emitted OpenCL has <=64 B acc arrays, 0 spill warnings, 0 REFUTED ISL."""
    dt = np.dtype(val_dtype)
    sched = sched_fn(*args, val_dtype=dt)
    assert sched.buildable == (True, ""), sched.buildable

    oracle = IslOracle()
    for fact in decided_facts(sched._source.term):
        assert fact.status is not Status.REFUTED, fact
        if fact.status is Status.ASSUMED:
            assert oracle.decide(fact.term).ok, fact
    assert not [f for f in sched.facts() if f.status.name == "REFUTED"]

    code = emit_code(sched)
    m_acc = re.search(r"\bacc\[(\d+)\]", code)
    assert m_acc is not None
    assert int(m_acc.group(1)) == expected_acc_elems
    assert int(m_acc.group(1)) * dt.itemsize <= 64

    rep = analyze_schedule(sched, device="generic_gpu")
    assert rep.private_mem_bytes <= 64
    assert rep.local_mem_bytes == 0
    assert rep.estimated_registers_per_item < 100
    assert not rep.high_warnings, rep.high_warnings


@pytest.mark.parametrize(
    ("val_dtype", "tb"),
    [
        (np.float64, 4),
        (np.complex128, 2),
    ],
)
def test_bug_a_orbit_outer_wg64_numerical_parity(val_dtype: type, tb: int) -> None:
    """New (4, 2, 64) FP64 and (2, 2, 64) c128 orbit kernels match NumPy."""
    queue = _make_queue()
    rng = np.random.default_rng(2026)
    dt = np.dtype(val_dtype)
    wg_h, th = 64, 2
    bn = wg_h * th  # 128
    n_b, n_s, n_t = tb * 6, 36, 400  # 3D q=8 target width (3 * 128 + 16 tail)

    def _rand(shape: tuple[int, ...]) -> np.ndarray:
        if dt.kind == "c":
            return (
                rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
            ).astype(dt)
        return rng.standard_normal(shape).astype(dt)

    src_h = _rand((n_b, n_s))
    t_orb_h = _rand((n_s, n_t))
    src_perm_h = rng.permutation(n_s).astype(np.int32)
    src_par_h = rng.integers(0, 8, size=n_s, dtype=np.uint8)
    tgt_par_h = rng.integers(0, 8, size=n_t, dtype=np.uint8)
    tbox_h = np.arange(n_b, dtype=np.int32).reshape(-1, tb)
    sbox_h = rng.integers(0, n_b, size=(n_b // tb, tb), dtype=np.int32)
    scale_h = _rand((n_b // tb, tb))
    b_code = np.uint8(5)

    def _signs(par: np.ndarray) -> np.ndarray:
        bits = (int(b_code) & 7) & par
        odd = (bits ^ (bits >> 1) ^ (bits >> 2)) & 1
        return np.where(odd == 0, 1.0, -1.0)

    src_sgn = _signs(src_par_h)
    tgt_sgn = _signs(tgt_par_h)
    ref = np.zeros((n_b, n_t), dtype=dt)
    for g in range(n_b // tb):
        for bi in range(tb):
            x_eff = src_sgn * src_h[sbox_h[g, bi], src_perm_h]
            ref[tbox_h[g, bi]] += scale_h[g, bi] * tgt_sgn * (x_eff @ t_orb_h)

    u_d = cla.zeros(queue, (n_b, n_t), dtype=dt)
    common = {
        "n_src": n_s,
        "n_tgt": n_t,
        "b_code": b_code,
        "src_l2": cla.to_device(queue, src_h),
        "T_orb": cla.to_device(queue, t_orb_h),
        "src_perm": cla.to_device(queue, src_perm_h),
        "src_par": cla.to_device(queue, src_par_h),
        "tgt_par": cla.to_device(queue, tgt_par_h),
        "tbox_idx": cla.to_device(queue, tbox_h),
        "sbox_idx": cla.to_device(queue, sbox_h),
        "scale": cla.to_device(queue, scale_h),
        "u_H": u_d,
    }
    n_gh = n_t // bn
    h_main = n_gh * bn
    h_rem = n_t - h_main
    pde_kernels.pde_orbit_list1_outer_gpu_schedule(
        tb, th, wg_h, val_dtype=dt
    ).launch(queue, n_gh=n_gh, **common).wait()
    pde_kernels.pde_orbit_list1_tiled_schedule("gpu", tb, 32, val_dtype=dt).launch(
        queue, n_h=h_rem, h_offset=h_main, **common
    ).wait()

    got = u_d.get(queue=queue)
    rel_err = float(
        np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-30)
    )
    assert rel_err < 1e-14, f"{dt} rel_err={rel_err:.2e}"


# }}}


# {{{ Bug B: 64-bit addressing audit and host/sub-buffer overflow tests


@pytest.mark.parametrize(
    ("name", "sched", "required_long_params", "checked_buffers"),
    [
        # List-1 kernels
        (
            "list1_canon_csr_gpu",
            list1_mod.list1_canon_csr_gpu_schedule("gpu", 32, 1),
            ("n_q",),
            ("box_gather_idx[", "target_gather_idx["),
        ),
        (
            "list1_canon_local_gpu",
            list1_mod.list1_canon_local_gpu_schedule(64, 32, np.float64),
            ("n_q",),
            ("box_gather_idx[", "target_gather_idx["),
        ),
        (
            "list1_zero_targets",
            list1_mod.list1_zero_targets_schedule("gpu", 32, 1),
            ("n_q",),
            ("target_gather_idx[",),
        ),
        (
            "list1_canon_csr_batch",
            list1_mod.list1_canon_csr_batch_schedule("gpu", 4, 32),
            ("n_q", "n_pts"),
            ("box_gather_idx[", "target_gather_idx[", "mode_coefs["),
        ),
        # tensor_ops kernels
        (
            "contract_axis_gpu",
            tensor_ops.contract_axis_schedule("gpu", 16, 1),
            ("n_in", "n_out", "inner"),
            ("x[", "out["),
        ),
        (
            "contract_last_axis_gpu",
            tensor_ops.contract_last_axis_gpu_schedule(64, 32, 8),
            ("n_in", "n_out"),
            ("x[", "out["),
        ),
        (
            "gather_boxes_gpu",
            tensor_ops.gather_boxes_schedule("gpu", 32, 1),
            ("stride",),
            ("src[", "out["),
        ),
        (
            "scatter_boxes_gpu",
            tensor_ops.scatter_boxes_schedule("gpu", 32, 1),
            ("stride",),
            ("src[", "out["),
        ),
        (
            "gather_leaf_particles_gpu",
            tensor_ops.gather_leaf_particles_schedule("gpu", 32, weighted=False),
            ("n_ch", "n_pts", "n_q"),
            ("values[", "gather_idx[", "out["),
        ),
        (
            "scatter_add_leaf_particles_gpu",
            tensor_ops.scatter_add_leaf_particles_schedule("gpu", 32, 1),
            ("n_ch", "n_pts", "n_q"),
            ("box_values[", "gather_idx[", "out["),
        ),
        (
            "permute_leaf_local_gpu",
            tensor_ops.permute_leaf_local_schedule("gpu", 32, 1),
            ("n_q",),
            ("src[", "out["),
        ),
        # PDE-conforming kernels
        (
            "pde_orbit_list1_csr_gpu",
            pde_kernels.pde_orbit_list1_csr_schedule("gpu", 32, 1),
            ("n_src", "n_tgt"),
            ("src_l2[", "u_H["),
        ),
        (
            "pde_orbit_list1_tiled_gpu",
            pde_kernels.pde_orbit_list1_tiled_schedule(
                "gpu", 16, 128, val_dtype=np.float32
            ),
            ("n_src", "n_tgt"),
            ("src_l2[", "u_H["),
        ),
        (
            "pde_orbit_list1_outer_gpu",
            pde_kernels.pde_orbit_list1_outer_gpu_schedule(
                4, 2, 64, val_dtype=np.float64
            ),
            ("n_src", "n_tgt"),
            ("src_l2[", "u_H["),
        ),
        (
            "pde_stream_case_list1_outer_gpu",
            pde_kernels.pde_stream_case_list1_outer_gpu_schedule(
                4, 2, 64, val_dtype=np.float64
            ),
            ("n_src", "n_tgt"),
            ("src_l2[", "u_H["),
        ),
        (
            "pde_compressed_list1_gpu_outer",
            pde_kernels.pde_compressed_list1_gpu_outer_schedule(
                4, 2, 64, val_dtype=np.float64
            ),
            ("n_src", "n_tgt"),
            ("src_l2[", "u_H["),
        ),
        (
            "pde_octant_butterfly_scatter_gpu",
            pde_kernels.pde_octant_butterfly_scatter_schedule("gpu", 32, 1),
            ("n_q", "n_par", "n_oct"),
            ("tgt_gidx[", "y_oct["),
        ),
        (
            "pde_octant_butterfly_scatter_batch_gpu",
            pde_kernels.pde_octant_butterfly_scatter_batch_schedule("gpu", 32),
            ("n_q", "n_par", "n_oct", "n_pts", "n_rhs"),
            ("tgt_gidx[", "y_oct[", "pot["),
        ),
        # DMK leaf kernels
        (
            "dmk_fill_uniform_leaf_gather_gpu",
            dmk_ops.dmk_fill_uniform_leaf_gather_schedule("gpu", 32, 1),
            ("n_q",),
            ("gather_idx[",),
        ),
        (
            "box_dmk_scaled_add_gpu",
            dmk_ops.box_dmk_scaled_add_schedule("gpu", 32, 1),
            ("n_q",),
            ("x_in[", "u_out["),
        ),
    ],
)
def test_bug_b_codegen_audit_64bit_indexing(
    name: str,
    sched: Schedule,
    required_long_params: tuple[str, ...],
    checked_buffers: tuple[str, ...],
) -> None:
    """Verify OpenCL uses 64-bit ``long`` strides and zero int32 stride casts."""
    assert sched.buildable == (True, ""), f"{name}: {sched.buildable}"
    code = emit_code(sched)
    for p in required_long_params:
        assert re.search(rf"\blong\s+const\s+{re.escape(p)}\b", code), (
            f"{name}: expected 64-bit 'long const {p}' parameter in emitted OpenCL"
        )
        # Ensure stride * box_id is never cast via 32-bit as_int(convert_uint(p) *)
        bad_cast = re.search(
            rf"as_int\s*\(\s*convert_uint\s*\(\s*{re.escape(p)}\s*\)\s*\*",
            code,
        )
        assert bad_cast is None, (
            f"{name}: found 32-bit overflow cast for {p}: {bad_cast.group(0)}"
        )

    for buf_tok in checked_buffers:
        matching_lines = [ln for ln in code.splitlines() if buf_tok in ln]
        assert matching_lines, f"{name}: expected buffer access {buf_tok!r}"
        assert any("as_long(" in ln for ln in matching_lines), (
            f"{name}: buffer {buf_tok!r} missing 64-bit as_long() indexing:\n"
            + "\n".join(matching_lines[:3])
        )


def test_bug_b_cuda_and_c_codegen_64bit_strides() -> None:
    """Verify CUDA and C backends emit 64-bit strides for large-buffer kernels."""
    k_ca = tensor_ops.contract_axis_kernel.specialize(
        T_x=np.float32, T_mat=np.float32, T_out=np.float32
    )
    s_cuda = Schedule(k_ca, target="cuda").on_groups(k_ca.b, axis=0)
    assert s_cuda.buildable == (True, ""), s_cuda.buildable
    cuda_code = emit_code(s_cuda)
    assert "long const n_in" in cuda_code
    assert "long const n_out" in cuda_code
    assert "long const inner" in cuda_code

    s_c = Schedule(k_ca, target="c").parallel(k_ca.b)
    assert s_c.buildable == (True, ""), s_c.buildable
    c_code = emit_code(s_c)
    assert "int64_t const n_in" in c_code
    assert "int64_t const n_out" in c_code
    assert "int64_t const inner" in c_code


def test_bug_b_host_offset_calculations_above_int32_no_wraparound() -> None:
    """Synthetic indices > 2^31 keep exact 64-bit offsets without wraparound."""
    # 1. Synthetic box_id * stride > 2^31 (10_000_000 * 512 = 5.12e9 > 2^31)
    box_ids = np.array([0, 4_194_304, 10_000_000], dtype=np.int64)
    stride = 512
    offsets = box_ids * stride
    compacted = pde_kernels._compact_index_array(offsets)
    assert compacted.dtype == np.int64
    assert compacted.tolist() == [0, 2_147_483_648, 5_120_000_000]

    # Small offsets still compact to int32 cleanly.
    small = pde_kernels._compact_index_array(
        np.array([0, 512, 1024], dtype=np.int64)
    )
    assert small.dtype == np.int32

    # 2. Multi-RHS batch box-index expansion above 2^31
    base_h = np.array([10_000_000], dtype=np.int64)
    n_rhs = 512
    expanded = pde_kernels._compact_index_array(
        (
            base_h[:, None] * np.int64(n_rhs)
            + np.arange(n_rhs, dtype=np.int64)[None, :]
        ).ravel()
    )
    assert expanded.dtype == np.int64
    assert int(expanded[0]) == 5_120_000_000
    assert int(expanded[-1]) == 5_120_000_511

    # 3. 44.6 GB fp32 tensor_contract_nd sub-buffer chunking alignment planner
    #    2_722_168 boxes x 4096 elems x 4 B = 44.6 GB (11.15B elems > 2^31)
    chunk_p16 = tensor_ops._compute_aligned_chunk_boxes(
        batch_size=2_722_168,
        in_row_elems=512,
        out_row_elems=4096,
        in_itemsize=4,
        out_itemsize=4,
        align_bytes=512,
    )
    assert chunk_p16 is not None
    assert 1 <= chunk_p16 < 2_722_168
    assert chunk_p16 * 4096 <= tensor_ops._MAX_I32_ELEMS
    assert (chunk_p16 * 512 * 4) % 512 == 0
    assert (chunk_p16 * 4096 * 4) % 512 == 0

    # Odd trailing size (p=17 -> 4913 elems, not divisible by 128) aligns cleanly
    chunk_p17 = tensor_ops._compute_aligned_chunk_boxes(
        batch_size=2_097_152,
        in_row_elems=512,
        out_row_elems=4913,
        in_itemsize=4,
        out_itemsize=4,
        align_bytes=512,
    )
    assert chunk_p17 is not None
    assert chunk_p17 * 4913 <= tensor_ops._MAX_I32_ELEMS
    assert (chunk_p17 * 512 * 4) % 512 == 0
    assert (chunk_p17 * 4913 * 4) % 512 == 0

    # 4. build_list1_loopy_plan preserves int64 gather indices when max >= 2^31
    queue = _make_queue()
    n_q = 1
    big_start = 5_120_000_000  # 10_000_000 * 512 > 2^31
    # Zero-copy broadcast_to view uses 4 B RAM while exposing >2^31 length.
    virtual_lids = np.broadcast_to(np.int32(0), (big_start + n_q,))

    fake_orbit = SimpleNamespace(
        n_q_points=n_q,
        dim=2,
        n_tables=1,
        n_orbits=1,
        encoding_base=5,
        encoding_shift=2,
        case_indices=np.zeros(64, dtype=np.int32),
        case_to_orbit=np.zeros(1, dtype=np.int32),
        case_sign=np.ones(1, dtype=np.float64),
    )
    plan = list1_mod.build_list1_loopy_plan(
        queue=queue,
        orbit_data=fake_orbit,  # type: ignore[arg-type]
        box_centers=np.zeros((2, 1), dtype=np.float64),
        box_levels=np.array([1], dtype=np.int32),
        box_target_starts=np.array([big_start], dtype=np.int64),
        box_target_counts=np.array([n_q], dtype=np.int32),
        particle_local_ids=virtual_lids,
        target_boxes=np.array([0], dtype=np.int32),
        neighbor_source_boxes_starts=np.array([0, 1], dtype=np.int64),
        neighbor_source_boxes_lists=np.array([0], dtype=np.int32),
        root_extent=1.0,
        table_root_extent=1.0,
        table_starting_level=0,
        case_encoding_bias=0.0,
        scaling_power=0,
        has_log_disp=False,
        per_level_tables=False,
        potential_kind=1,
    )
    assert plan is not None
    assert plan.box_gather_idx_i32_dev is None
    assert plan.target_gather_idx_i32_dev is None
    assert plan.box_gather_idx_dev.dtype == np.int64
    got_gidx = plan.box_gather_idx_dev.get(queue=queue)
    assert got_gidx.tolist() == [[big_start]]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("accumulate", [False, True])
def test_bug_b_tensor_contract_nd_sub_buffer_chunking_parity(
    monkeypatch: pytest.MonkeyPatch, dtype: type, accumulate: bool
) -> None:
    """Forced multi-chunk 64-bit sub-buffer path matches NumPy across chunks."""
    queue = _make_queue()
    rng = np.random.default_rng(77)
    dt = np.dtype(dtype)
    align_bytes = max(
        1, int(getattr(queue.device, "mem_base_addr_align", 4096)) // 8
    )
    # Choose batch_size and shapes so multiple aligned sub-buffer chunks execute.
    in_axes = (4, 4, 4)  # 64 elems/box
    out_axes = (4, 4, 4)
    min_step = align_bytes // np.gcd(align_bytes, 64 * dt.itemsize)
    chunk_cap_elems = max(256, int(min_step) * 64 * 2)
    batch_size = max(int(min_step) * 5 + 3, 21)

    x_h = rng.standard_normal((batch_size, *in_axes)).astype(dt)
    mats_h = [
        rng.standard_normal((out_axes[a], in_axes[a])).astype(dt) for a in range(3)
    ]
    init_h = (
        rng.standard_normal((batch_size, *out_axes)).astype(dt)
        if accumulate
        else np.zeros((batch_size, *out_axes), dtype=dt)
    )

    ref = np.einsum(
        "nijk,ai,bj,ck->nabc",
        x_h.astype(np.float64),
        mats_h[0].astype(np.float64),
        mats_h[1].astype(np.float64),
        mats_h[2].astype(np.float64),
        optimize=True,
    )
    if accumulate:
        ref = ref + init_h.astype(np.float64)

    sub_calls = 0
    orig_sub = tensor_ops._sub_buffer_chunk_view

    def _counting_sub(*args, **kwargs):
        nonlocal sub_calls
        sub_calls += 1
        return orig_sub(*args, **kwargs)

    monkeypatch.setattr(tensor_ops, "_MAX_I32_ELEMS", chunk_cap_elems)
    monkeypatch.setattr(tensor_ops, "_sub_buffer_chunk_view", _counting_sub)
    x_d = cla.to_device(queue, x_h)
    mats_d = [cla.to_device(queue, m) for m in mats_h]
    out_d = cla.to_device(queue, init_h.copy())

    res_d, evt = tensor_ops.tensor_contract_nd(
        queue, x_d, mats_d, out_dev=out_d, accumulate=accumulate
    )
    evt.wait()
    assert sub_calls > 2, f"expected sub-buffer launches, got {sub_calls}"
    got = res_d.get(queue=queue)
    rel_err = float(
        np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-30)
    )
    tol = 1e-13 if dt == np.dtype(np.float64) else 1e-5
    assert rel_err < tol, f"{dt} accumulate={accumulate} rel_err={rel_err:.2e}"


def test_bug_b_per_box_pack_fp16_sub_buffer_chunking_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forced multi-chunk 64-bit sub-buffer and offset fallback match ref."""
    queue = _make_queue()
    rng = np.random.default_rng(123)
    align_bytes = max(
        1, int(getattr(queue.device, "mem_base_addr_align", 4096)) // 8
    )
    n_q = 64
    min_step = int(align_bytes // np.gcd(align_bytes, 4))
    n_boxes = max(min_step * 2 + 7, 40)
    x_h = rng.standard_normal((n_boxes, n_q)).astype(np.float32)
    x_d = cla.to_device(queue, x_h)

    ref_bits_d, ref_sc_d, ref_evt = tensor_ops.per_box_pack_fp16(queue, x_d)
    ref_evt.wait()
    ref_bits = ref_bits_d.get(queue=queue)
    ref_sc = ref_sc_d.get(queue=queue)

    # 1. Aligned zero-copy sub-buffer path (proves sub-buffer loop executes).
    sub_calls = 0
    orig_sub = tensor_ops._sub_buffer_chunk_view

    def _counting_sub(*args, **kwargs):
        nonlocal sub_calls
        sub_calls += 1
        return orig_sub(*args, **kwargs)

    monkeypatch.setattr(tensor_ops, "_MAX_I32_ELEMS", min_step * n_q)
    monkeypatch.setattr(tensor_ops, "_sub_buffer_chunk_view", _counting_sub)
    got_bits_d, got_sc_d, got_evt = tensor_ops.per_box_pack_fp16(queue, x_d)
    got_evt.wait()
    assert sub_calls > 2, f"expected sub-buffer launches, got {sub_calls}"
    assert np.array_equal(got_sc_d.get(queue=queue), ref_sc)
    assert np.array_equal(got_bits_d.get(queue=queue), ref_bits)

    # 2. Unaligned copy-chunk fallback with nonzero input/scales array offsets.
    x_pad = cla.to_device(
        queue, np.vstack([np.zeros((1, n_q), dtype=np.float32), x_h])
    )
    x_off = x_pad[1:]
    sc_pad = cla.zeros(queue, (n_boxes + 1,), dtype=np.float32)
    sc_off = sc_pad[1:]
    assert x_off.offset > 0 and sc_off.offset > 0
    monkeypatch.setattr(tensor_ops, "_MAX_I32_ELEMS", 512)
    got2_bits_d, got2_sc_d, got2_evt = tensor_ops.per_box_pack_fp16(
        queue, x_off, scales_dev=sc_off
    )
    got2_evt.wait()
    assert np.array_equal(got2_sc_d.get(queue=queue), ref_sc)
    assert np.array_equal(got2_bits_d.get(queue=queue), ref_bits)


def test_bug_b_native_c_rejects_lossy_int64_index_narrowing() -> None:
    """NativeCKernel raises OverflowError instead of silently wrapping int64."""
    from volumential._runtime.native_c_backend import gather_leaf_particles_native_c

    src = np.ones((1, 4), dtype=np.float64)
    bad_gidx = np.array([[0, 1 << 31]], dtype=np.int64)
    with pytest.raises(OverflowError, match="int32"):
        gather_leaf_particles_native_c(src, bad_gidx)


# }}}
