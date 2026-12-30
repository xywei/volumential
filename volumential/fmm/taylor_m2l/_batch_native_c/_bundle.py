# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` compiler for batched ``TaylorM2L``.

Lifts natural single-RHS ``@kernel``s onto runtime ``K`` or compile-time AVX-512
``tile_k`` (``4``, ``8``, ``16``) via :meth:`~loopty.Schedule.batch` and
:meth:`~loopty.Schedule.split` (``tail="peel"``), compiling each solver family
(pack/unpack, far-field M2L/P2M/M2M/L2L/L2P/List34, PDE-conforming List 1) into
one cached shared library per family with **1 ``cc`` invocation** and automatic
scoped x86 MXCSR FTZ+DAZ via :meth:`~loopty.Schedule.with_ftz`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle
from loopty.backends.c_cache import clear_c_cache_memory

from volumential._runtime.native_c_backend import (
    _with_volumential_cache_dir,
    find_c_compiler,
)
from volumential.fmm._exp_m2l_native_c._bundle import _BundledCKernel, _with_c_opts
from volumential.fmm.taylor_m2l._batch_native_c._kernels_far import (
    _nb_rhs,
    _taylor_dense_matvec_single,
    _taylor_e2e_merge_single,
    _taylor_e2e_precomp_csr_single,
    _taylor_e2e_precomp_fp16_csr_single,
    _taylor_e2e_split_y_single,
    _taylor_e2e_split_z_single,
    _taylor_e2t_azimuthal_single,
    _taylor_e2t_radial_cone_single,
    _taylor_gather_leaf_single,
    _taylor_l2l_apply_wh_single,
    _taylor_l2p_single,
    _taylor_list34_csr_single,
    _taylor_m2m_apply_wh_single,
    _taylor_monopole_csr_single,
    _taylor_octant_wh_bwd_single,
    _taylor_octant_wh_fwd_single,
    _taylor_p2m_single,
    _taylor_scatter_pot_single,
    _taylor_sparse_apply_single,
    _taylor_svd_m2l_csr_single,
    _taylor_t2e_azimuthal_single,
    _taylor_t2e_radial_cone_single,
    taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel,
    taylor_batch_extract_modes_to_k_minor_cpu_kernel,
    taylor_batch_gather_to_k_major_cpu_kernel,
    taylor_batch_pack_leading_perm_cpu_kernel,
    taylor_batch_pack_trailing_perm_cpu_kernel,
    taylor_batch_transpose_cpu_kernel,
    taylor_batch_unpack_leading_perm_cpu_kernel,
)
from volumential.fmm.taylor_m2l._batch_native_c._kernels_pde import (
    _taylor_add_disp_single,
    _taylor_box_disp_mass_single,
    _taylor_compressed_list1_csr_single,
    _taylor_octant_butterfly_single,
    _taylor_orbit_apply_single,
    _taylor_orbit_pack_single,
    _taylor_parity_matvec_bscale_single,
    _taylor_parity_matvec_single,
    _taylor_stream_step_single,
    _taylor_svd_proj_single,
)


_TILED_K_VALUES = (4, 8, 16)


def _is_tiled_k(n_rhs: int) -> bool:
    """Return ``True`` when *n_rhs* selects a compile-time AVX-512 ``tile_k``."""
    return int(n_rhs) in _TILED_K_VALUES


def _list1_tile_ph(dt: np.dtype[Any], tile_k: int) -> tuple[int, int]:
    """Select ``(tile_p, tile_h)`` fitting ``tile_p * tile_h * n_vec`` in ZMMs."""
    is_f64 = np.dtype(dt) == np.dtype(np.float64)
    if is_f64 and tile_k == 16:
        return (2, 4)
    if (is_f64 and tile_k == 8) or (not is_f64 and tile_k == 16):
        return (4, 4)
    return (4, 8)


def _batch_size(tile_k: int | None) -> Any:
    """Return compile-time ``tile_k`` or runtime symbolic ``_nb_rhs``."""
    return int(tile_k) if tile_k is not None else _nb_rhs


def _dt_tag(dt: np.dtype[Any]) -> str:
    return "f32" if np.dtype(dt) == np.dtype(np.float32) else "f64"


# ---------------------------------------------------------------------------
# Schedule Builders via Schedule.batch + Schedule.split(tail="peel") + with_ftz
# ---------------------------------------------------------------------------


def _build_b_transpose_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_transpose_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return _with_c_opts(Schedule(k, target="c").parallel(k.i).simd(k.j))


def _build_b_pack_lead_perm_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_pack_leading_perm_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return _with_c_opts(Schedule(k, target="c").parallel(k.i).simd(k.k))


def _build_b_pack_trail_perm_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_pack_trailing_perm_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return _with_c_opts(Schedule(k, target="c").parallel(k.i).simd(k.k))


def _build_b_unpack_lead_perm_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_unpack_leading_perm_cpu_kernel.specialize(
        T_val_b=dt, T_out_b=dt
    )
    return _with_c_opts(Schedule(k, target="c").parallel(k.i))


def _build_b_gather_k_major_sched(dt: np.dtype[Any]) -> Schedule:
    k = taylor_batch_gather_to_k_major_cpu_kernel.specialize(T_val_b=dt, T_out_b=dt)
    return _with_c_opts(Schedule(k, target="c").parallel(k.b).simd(k.q))


def _build_b_extract_k_minor_sched(dt: np.dtype[Any], use_scale: bool) -> Schedule:
    if use_scale:
        k = taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel.specialize(
            T_val_b=dt, T_mat_b=dt, T_out_b=dt
        )
    else:
        k = taylor_batch_extract_modes_to_k_minor_cpu_kernel.specialize(
            T_val_b=dt, T_out_b=dt
        )
    return _with_c_opts(Schedule(k, target="c").parallel(k.b).simd(k.k))


def _build_b_gather_leaf_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_gather_leaf_single.specialize(T_val_b=dt, T_out_b=dt)
    kb = k.batch(
        "k", _batch_size(tile_k), layout="trailing", shared_arrays={"box_gidx"}
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_scatter_pot_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_scatter_pot_single.specialize(T_val_b=dt, T_out_b=dt)
    kb = k.batch(
        "k", _batch_size(tile_k), layout="trailing", shared_arrays={"box_gidx"}
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_p2m_sched(dt: np.dtype[Any], tile_k: int | None = None) -> Schedule:
    k = _taylor_p2m_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"box_gidx", "p2m_mat_t", "dst_idx"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_p2m_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    """Build compile-time ``tile_k`` batched P2M schedule."""
    return _build_b_p2m_sched(dt, int(tile_k))


def _build_b_wh_fwd_sched(dt: np.dtype[Any], tile_k: int | None = None) -> Schedule:
    k = _taylor_octant_wh_fwd_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"child_ids", "child_valid", "wh_signs"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.p).simd(kb.k))


def _build_b_m2m_sched(
    dt: np.dtype[Any], accumulate: bool = True, tile_k: int | None = None
) -> Schedule:
    k = _taylor_m2m_apply_wh_single.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"t_m2m_t", "par_xor_t", "dst_parent"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.p).simd(kb.k))


def _build_b_l2l_sched(dt: np.dtype[Any], tile_k: int | None = None) -> Schedule:
    k = _taylor_l2l_apply_wh_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"src_parent", "t_l2l_val", "t_l2l_row"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.p).simd(kb.k))


def _build_b_wh_bwd_sched(dt: np.dtype[Any], tile_k: int | None = None) -> Schedule:
    k = _taylor_octant_wh_bwd_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"wh_signs", "child_parent_idx", "child_oct", "child_dst"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.i).simd(kb.k))


def _build_b_l2p_sched(
    dt: np.dtype[Any], accumulate: bool = True, tile_k: int | None = None
) -> Schedule:
    k = _taylor_l2p_single.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"src_idx", "l2p_mat_t", "box_gidx"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_l2p_tiled_sched(
    dt: np.dtype[Any], tile_k: int, accumulate: bool = True
) -> Schedule:
    """Build compile-time ``tile_k`` batched L2P schedule."""
    return _build_b_l2p_sched(dt, bool(accumulate), int(tile_k))


def _build_b_sparse_sched(
    dt: np.dtype[Any], accumulate: bool, tile_k: int | None = None
) -> Schedule:
    k = _taylor_sparse_apply_single.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"w_val_t", "w_col_t"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_t2e_rad_sched(dt: np.dtype[Any], tile_k: int | None = None) -> Schedule:
    k = _taylor_t2e_radial_cone_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"lam2", "t2e_lm", "t2e_lm_srho"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_t2e_az_sched(dt: np.dtype[Any], tile_k: int | None = None) -> Schedule:
    k = _taylor_t2e_azimuthal_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={
            "ring_mode_idx",
            "even_ch_idx",
            "odd_ch_idx",
            "az_ev_t",
            "az_od_t",
        },
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_e2e_precomp_sched(
    dt: np.dtype[Any], tile_mu: int | None = None, tile_k: int | None = None
) -> Schedule:
    k = _taylor_e2e_precomp_csr_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"phi_re", "phi_im", "pair_sbox", "pair_cid"},
    )
    sched = Schedule(kb, target="c").parallel(kb.t)
    if tile_mu is not None and tile_k is not None:
        sched = (
            sched.split(kb.mu, int(tile_mu), tail="peel")
            .interchange(kb.mu.outer, kb.j)
            .unroll(kb.mu.inner)
        )
    return _with_c_opts(sched.simd(kb.k))


def _build_b_e2e_precomp_tiled_sched(
    dt: np.dtype[Any], tile_mu: int, tile_k: int
) -> Schedule:
    """Build peeled register-tiled ``(tile_mu, tile_k)`` precomputed E2E schedule."""
    return _build_b_e2e_precomp_sched(dt, int(tile_mu), int(tile_k))


def _build_b_e2e_fp16_sched(
    tile_mu: int | None = None, tile_k: int | None = None
) -> Schedule:
    k = _taylor_e2e_precomp_fp16_csr_single
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"phi_re", "phi_im", "pair_sbox", "pair_cid"},
    )
    sched = Schedule(kb, target="c").parallel(kb.t)
    if tile_mu is not None and tile_k is not None:
        sched = (
            sched.split(kb.mu, int(tile_mu), tail="peel")
            .interchange(kb.mu.outer, kb.j)
            .unroll(kb.mu.inner)
        )
    return _with_c_opts(sched.simd(kb.k))


def _build_b_monopole_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_monopole_csr_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"pair_sbox", "zero_mode"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.t).simd(kb.k))


def _build_b_e2e_merge_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_e2e_merge_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"slab_children", "slab_valid", "sh_re", "sh_im"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.sl).simd(kb.k))


def _build_b_e2e_split_z_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_e2e_split_z_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={
            "tgt_slab0",
            "tgt_slab1",
            "tgt_has1",
            "tgt_use_decay0",
            "tgt_xy_id",
            "decay_one",
            "xy_re",
            "xy_im",
        },
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.t).simd(kb.k))


def _build_b_e2e_split_y_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_e2e_split_y_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"tgt_slab", "tgt_x_id", "x_re", "x_im"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.t).simd(kb.k))


def _build_b_e2t_az_sched(dt: np.dtype[Any], tile_k: int | None = None) -> Schedule:
    k = _taylor_e2t_azimuthal_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={
            "ring_mode_idx",
            "even_m_idx",
            "odd_m_idx",
            "az_c_ev_t",
            "az_s_ev_t",
            "az_c_od_t",
            "az_s_od_t",
        },
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_e2t_rad_sched(dt: np.dtype[Any], tile_k: int | None = None) -> Schedule:
    k = _taylor_e2t_radial_cone_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"e2t_w0", "e2t_w1"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_dense_matvec_sched(
    dt: np.dtype[Any], accumulate: bool, tile_k: int | None = None
) -> Schedule:
    k = _taylor_dense_matvec_single.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    kb = k.batch("k", _batch_size(tile_k), layout="trailing", shared_arrays={"mat"})
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_svd_m2l_sched(dt: np.dtype[Any], tile_k: int | None = None) -> Schedule:
    k = _taylor_svd_m2l_csr_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={
            "c_quad",
            "u_sgn_lut",
            "v_sgn_lut",
            "cid_qid",
            "cid_fxy",
            "pair_sbox",
            "pair_cid",
        },
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.t).simd(kb.k))


def _build_b_list34_sched(
    dt: np.dtype[Any], accumulate: bool, tile_k: int | None = None
) -> Schedule:
    k = _taylor_list34_csr_single.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={
            "case_mats",
            "pair_sbox",
            "pair_case",
            "pair_scale",
            "dst_idx",
        },
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.t).simd(kb.k))


# --- PDE-conforming List-1 schedules ---


def _build_b_parity_matvec_sched(
    val_dt: np.dtype[Any],
    out_dt: np.dtype[Any],
    accumulate: bool,
    use_box_scale: bool,
    tile_k: int | None = None,
) -> Schedule:
    if use_box_scale:
        k = _taylor_parity_matvec_bscale_single.specialize(
            T_val_b=val_dt,
            T_mat_b=val_dt,
            T_out_b=out_dt,
            accumulate=bool(accumulate),
        )
        shared = {"mat_vals", "col_idx", "src_idx", "dst_idx", "box_scale"}
    else:
        k = _taylor_parity_matvec_single.specialize(
            T_val_b=val_dt,
            T_mat_b=val_dt,
            T_out_b=out_dt,
            accumulate=bool(accumulate),
        )
        shared = {"mat_vals", "col_idx", "src_idx", "dst_idx"}
    kb = k.batch("k", _batch_size(tile_k), layout="trailing", shared_arrays=shared)
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_octant_butterfly_sched(
    val_dt: np.dtype[Any],
    out_dt: np.dtype[Any],
    accumulate: bool,
    tile_k: int | None = None,
) -> Schedule:
    k = _taylor_octant_butterfly_single.specialize(
        T_val_b=val_dt, T_mat_b=val_dt, T_out_b=out_dt, accumulate=bool(accumulate)
    )
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"node_oct_idx", "node_par_signs", "tgt_gidx"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_box_disp_mass_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_box_disp_mass_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"disp_w_src", "box_scale"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.b).simd(kb.k))


def _build_b_add_disp_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_add_disp_single.specialize(T_val_b=dt, T_out_b=dt)
    kb = k.batch(
        "k", _batch_size(tile_k), layout="trailing", shared_arrays={"pair_sbox"}
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.ti).simd(kb.k))


def _build_b_orbit_pack_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_orbit_pack_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"src_perm", "src_sgn", "sbox_idx", "scale"},
    )
    return _with_c_opts(Schedule(kb, target="c").parallel(kb.p).simd(kb.k))


def _build_b_orbit_apply_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_orbit_apply_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"t_orb", "tgt_sgn", "tbox_idx"},
    )
    sched = Schedule(kb, target="c").parallel(kb.p)
    if tile_k is not None:
        _, th = _list1_tile_ph(dt, int(tile_k))
        sched = sched.split(kb.h, th, tail="peel").unroll(kb.h.inner)
    return _with_c_opts(sched.simd(kb.k))


def _build_b_svd_proj_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_svd_proj_single.specialize(T_val_b=dt, T_mat_b=dt, T_out_b=dt)
    kb = k.batch(
        "k", _batch_size(tile_k), layout="trailing", shared_arrays={"u_mat"}
    )
    sched = Schedule(kb, target="c").parallel(kb.p)
    if tile_k is not None:
        _, tr = _list1_tile_ph(dt, int(tile_k))
        sched = sched.split(kb.r, tr, tail="peel").unroll(kb.r.inner)
    return _with_c_opts(sched.simd(kb.k))


def _build_b_stream_step_sched(
    dt: np.dtype[Any], accumulate: bool, tile_k: int | None = None
) -> Schedule:
    k = _taylor_stream_step_single.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt, accumulate=bool(accumulate)
    )
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"t_case", "sbox_idx", "tbox_idx", "scale"},
    )
    sched = Schedule(kb, target="c").parallel(kb.p)
    if tile_k is not None:
        _, th = _list1_tile_ph(dt, int(tile_k))
        sched = sched.split(kb.h, th, tail="peel").unroll(kb.h.inner)
    return _with_c_opts(sched.simd(kb.k))


def _build_b_compressed_list1_sched(
    dt: np.dtype[Any], tile_k: int | None = None
) -> Schedule:
    k = _taylor_compressed_list1_csr_single.specialize(
        T_val_b=dt, T_mat_b=dt, T_out_b=dt
    )
    kb = k.batch(
        "k",
        _batch_size(tile_k),
        layout="trailing",
        shared_arrays={"t_cases", "pair_sbox", "pair_cid", "pair_scale"},
    )
    sched = Schedule(kb, target="c").parallel(kb.ti)
    if tile_k is not None:
        sched = sched.split(kb.h, 8, tail="peel").unroll(kb.h.inner)
    return _with_c_opts(sched.simd(kb.k))


def all_taylor_batch_native_c_schedules(
    dtype: Any = np.float64,
) -> tuple[Schedule, ...]:
    """Return every batched Native-C ``Schedule`` for formal ISL gates."""
    dt = np.dtype(dtype)
    tk = 16 if dt == np.dtype(np.float32) else 8
    out: list[Schedule] = [
        _build_b_transpose_sched(dt),
        _build_b_pack_lead_perm_sched(dt),
        _build_b_pack_trail_perm_sched(dt),
        _build_b_unpack_lead_perm_sched(dt),
        _build_b_gather_k_major_sched(dt),
        _build_b_extract_k_minor_sched(dt, False),
        _build_b_extract_k_minor_sched(dt, True),
        _build_b_gather_leaf_sched(dt),
        _build_b_scatter_pot_sched(dt),
        _build_b_p2m_sched(dt),
        _build_b_p2m_tiled_sched(dt, tk),
        _build_b_wh_fwd_sched(dt),
        _build_b_m2m_sched(dt, True),
        _build_b_m2m_sched(dt, True, tk),
        _build_b_l2l_sched(dt),
        _build_b_wh_bwd_sched(dt),
        _build_b_l2p_sched(dt, True),
        _build_b_l2p_tiled_sched(dt, tk, True),
        _build_b_sparse_sched(dt, False),
        _build_b_sparse_sched(dt, True, tk),
        _build_b_t2e_rad_sched(dt),
        _build_b_t2e_rad_sched(dt, tk),
        _build_b_t2e_az_sched(dt),
        _build_b_t2e_az_sched(dt, tk),
        _build_b_e2e_precomp_sched(dt),
        _build_b_e2e_precomp_tiled_sched(dt, 8, tk),
        _build_b_e2e_fp16_sched(),
        _build_b_e2e_fp16_sched(8, tk),
        _build_b_monopole_sched(dt),
        _build_b_e2e_merge_sched(dt, tk),
        _build_b_e2e_split_z_sched(dt, tk),
        _build_b_e2e_split_y_sched(dt, tk),
        _build_b_e2t_az_sched(dt, tk),
        _build_b_e2t_rad_sched(dt, tk),
        _build_b_dense_matvec_sched(dt, False, tk),
        _build_b_svd_m2l_sched(dt, tk),
        _build_b_list34_sched(dt, False),
        _build_b_list34_sched(dt, True),
        _build_b_parity_matvec_sched(dt, dt, False, False, tk),
        _build_b_parity_matvec_sched(dt, dt, True, False, tk),
        _build_b_parity_matvec_sched(dt, dt, False, True, tk),
        _build_b_octant_butterfly_sched(dt, dt, False, tk),
        _build_b_octant_butterfly_sched(dt, dt, True, tk),
        _build_b_box_disp_mass_sched(dt),
        _build_b_add_disp_sched(dt),
        _build_b_orbit_pack_sched(dt, tk),
        _build_b_orbit_apply_sched(dt, tk),
        _build_b_svd_proj_sched(dt, tk),
        _build_b_stream_step_sched(dt, False, tk),
        _build_b_stream_step_sched(dt, True, tk),
        _build_b_compressed_list1_sched(dt, tk),
    ]
    return tuple(out)


# ---------------------------------------------------------------------------
# Single-cc Solver-Family StageBundles (1 cc invocation per family)
# ---------------------------------------------------------------------------

_BATCH_BUNDLE_LOCK = threading.Lock()
_BATCH_BUNDLE_CACHE: dict[tuple[Any, ...], dict[str, _BundledCKernel]] = {}


def _compile_batch_bundle(
    cache_key: tuple[Any, ...],
    bundle_name: str,
    build_stages: Callable[[], Mapping[str, Schedule]],
) -> dict[str, _BundledCKernel]:
    """Compile *build_stages* into one cached ``.so`` via ``StageBundle``."""
    hit = _BATCH_BUNDLE_CACHE.get(cache_key)
    if hit is not None:
        return hit
    with _BATCH_BUNDLE_LOCK:
        hit = _BATCH_BUNDLE_CACHE.get(cache_key)
        if hit is not None:
            return hit
    stages = build_stages()
    cc = find_c_compiler()
    with _with_volumential_cache_dir():
        compiled = StageBundle(
            stages,
            name=bundle_name,
            explicit_cc=cc,
        ).compile()
    wrapped: dict[str, _BundledCKernel] = {}
    for nm in stages:
        h = compiled[nm]
        auto_fn = getattr(h, "auto_checking_once", None)
        if callable(auto_fn):
            h = auto_fn()
        wrapped[nm] = _BundledCKernel(h, compiled)
    with _BATCH_BUNDLE_LOCK:
        _BATCH_BUNDLE_CACHE[cache_key] = wrapped
    return wrapped


def _b_pack_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile all pack/unpack/gather/extract/scatter stages in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    return _compile_batch_bundle(
        ("pack", dt.str),
        f"taylor_batch_pack_{_dt_tag(dt)}",
        lambda: {
            "transpose": _build_b_transpose_sched(dt),
            "pack_lead_perm": _build_b_pack_lead_perm_sched(dt),
            "pack_trail_perm": _build_b_pack_trail_perm_sched(dt),
            "unpack_lead_perm": _build_b_unpack_lead_perm_sched(dt),
            "gather_k_major": _build_b_gather_k_major_sched(dt),
            "extract_plain": _build_b_extract_k_minor_sched(dt, False),
            "extract_scaled": _build_b_extract_k_minor_sched(dt, True),
            "gather_leaf": _build_b_gather_leaf_sched(dt),
            "scatter_pot": _build_b_scatter_pot_sched(dt),
        },
    )


def _b_far_bundle(dt_str: str, tile_k: int | None) -> dict[str, _BundledCKernel]:
    """Compile hierarchy + monomial-exp far-field stages in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    tk = int(tile_k) if tile_k is not None else None
    ktag = f"k{tk}" if tk is not None else "kd"
    tmu = 8 if tk is not None else None
    return _compile_batch_bundle(
        ("far", dt.str, tk),
        f"taylor_batch_far_{_dt_tag(dt)}_{ktag}",
        lambda: {
            "p2m": _build_b_p2m_sched(dt, tk),
            "wh_fwd": _build_b_wh_fwd_sched(dt, tk),
            "m2m_ow": _build_b_m2m_sched(dt, False, tk),
            "m2m_acc": _build_b_m2m_sched(dt, True, tk),
            "l2l": _build_b_l2l_sched(dt, tk),
            "wh_bwd": _build_b_wh_bwd_sched(dt, tk),
            "l2p_ow": _build_b_l2p_sched(dt, False, tk),
            "l2p_acc": _build_b_l2p_sched(dt, True, tk),
            "sparse_ow": _build_b_sparse_sched(dt, False, tk),
            "sparse_acc": _build_b_sparse_sched(dt, True, tk),
            "t2e_rad": _build_b_t2e_rad_sched(dt, tk),
            "t2e_az": _build_b_t2e_az_sched(dt, tk),
            "e2e_precomp": _build_b_e2e_precomp_sched(dt, tmu, tk),
            "monopole": _build_b_monopole_sched(dt, tk),
            "e2e_merge": _build_b_e2e_merge_sched(dt, tk),
            "e2e_split_z": _build_b_e2e_split_z_sched(dt, tk),
            "e2e_split_y": _build_b_e2e_split_y_sched(dt, tk),
            "e2t_az": _build_b_e2t_az_sched(dt, tk),
            "e2t_rad": _build_b_e2t_rad_sched(dt, tk),
        },
    )


def _b_far_svd_bundle(dt_str: str, tile_k: int | None) -> dict[str, _BundledCKernel]:
    """Compile batched SVD-M2L far-field stages in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    tk = int(tile_k) if tile_k is not None else None
    ktag = f"k{tk}" if tk is not None else "kd"
    return _compile_batch_bundle(
        ("far_svd", dt.str, tk),
        f"taylor_batch_far_svd_{_dt_tag(dt)}_{ktag}",
        lambda: {
            "dense_ow": _build_b_dense_matvec_sched(dt, False, tk),
            "dense_acc": _build_b_dense_matvec_sched(dt, True, tk),
            "svd_m2l": _build_b_svd_m2l_sched(dt, tk),
        },
    )


def _b_far_list34_bundle(
    dt_str: str, tile_k: int | None
) -> dict[str, _BundledCKernel]:
    """Compile adaptive List-3 / List-4 batched stages in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    tk = int(tile_k) if tile_k is not None else None
    ktag = f"k{tk}" if tk is not None else "kd"
    return _compile_batch_bundle(
        ("far_list34", dt.str, tk),
        f"taylor_batch_far_l34_{_dt_tag(dt)}_{ktag}",
        lambda: {
            "list34_ow": _build_b_list34_sched(dt, False, tk),
            "list34_acc": _build_b_list34_sched(dt, True, tk),
        },
    )


def _b_pde_bundle(
    val_dt_str: str, out_dt_str: str, tile_k: int | None
) -> dict[str, _BundledCKernel]:
    """Compile all batched PDE-conforming List-1 stages in **1 ``cc`` call**."""
    vdt, odt = np.dtype(val_dt_str), np.dtype(out_dt_str)
    tk = int(tile_k) if tile_k is not None else None
    ktag = f"k{tk}" if tk is not None else "kd"

    def _build() -> dict[str, Schedule]:
        stages: dict[str, Schedule] = {
            "parity_ow": _build_b_parity_matvec_sched(vdt, odt, False, False, tk),
            "parity_acc": _build_b_parity_matvec_sched(vdt, odt, True, False, tk),
            "parity_bscale": _build_b_parity_matvec_sched(vdt, odt, False, True, tk),
            "butterfly_ow": _build_b_octant_butterfly_sched(vdt, odt, False, tk),
            "butterfly_acc": _build_b_octant_butterfly_sched(vdt, odt, True, tk),
        }
        if vdt == odt:
            stages.update(
                {
                    "box_disp_mass": _build_b_box_disp_mass_sched(vdt, tk),
                    "add_disp": _build_b_add_disp_sched(vdt, tk),
                    "orbit_pack": _build_b_orbit_pack_sched(vdt, tk),
                    "orbit_apply": _build_b_orbit_apply_sched(vdt, tk),
                    "svd_proj": _build_b_svd_proj_sched(vdt, tk),
                    "stream_ow": _build_b_stream_step_sched(vdt, False, tk),
                    "stream_acc": _build_b_stream_step_sched(vdt, True, tk),
                    "compressed_l1": _build_b_compressed_list1_sched(vdt, tk),
                }
            )
        return stages

    return _compile_batch_bundle(
        ("pde", vdt.str, odt.str, tk),
        f"taylor_batch_pde_{_dt_tag(vdt)}_{_dt_tag(odt)}_{ktag}",
        _build,
    )


def _b_e2e_fp16_knl(tile_k: int | None = None) -> _BundledCKernel:
    """Return compiled batched FP16-storage precomputed E2E stage."""
    tk = int(tile_k) if tile_k is not None else None
    ktag = f"k{tk}" if tk is not None else "kd"
    tmu = 8 if tk is not None else None
    return _compile_batch_bundle(
        ("e2e_fp16", tk),
        f"taylor_batch_e2e_fp16_{ktag}",
        lambda: {"e2e_fp16": _build_b_e2e_fp16_sched(tmu, tk)},
    )["e2e_fp16"]


def clear_taylor_batch_native_c_cache() -> None:
    """Clear all cached compiled batched ``TaylorM2L`` StageBundles."""
    with _BATCH_BUNDLE_LOCK:
        _BATCH_BUNDLE_CACHE.clear()
    clear_c_cache_memory()
