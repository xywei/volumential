# SPDX-License-Identifier: MIT
"""Loopty native-C and verified AOT backend helpers for Fast BBQ."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._bbq_aot_helpers import (
    BBQAOTHelpers,
    bbq_aot_helpers_available,
    bbq_aot_helpers_info,
    load_bbq_aot_helpers,
)
from volumential.fmm._bbq_kernels import (
    make_bbq_rows as _make_bbq_rows,
    native_c_bbq_kernel as _bbq_kernel,
)
from volumential.fmm.compressed_bbq import IntrinsicPatchSurface


def _f64p(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous ``float64`` array view/copy for AOT calls."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32p(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous ``int32`` array view/copy for AOT calls."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def _i64p(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous ``int64`` array view/copy for AOT calls."""
    return np.ascontiguousarray(arr, dtype=np.int64)


def _can_use_compiled(
    surface: IntrinsicPatchSurface,
    order: int,
    use_compiled: bool,
) -> bool:
    """Return ``True`` iff compiled Loopty/AOT kernels are enabled and valid."""
    return bool(
        use_compiled and surface.quad_order <= 20 and 0 <= int(order) <= 32
    )


def _get_bbq_fast_lib() -> BBQAOTHelpers | None:
    """Load (or compile once with SHA-256 verification) the BBQ AOT helpers."""
    return load_bbq_aot_helpers()


def bbq_fast_backend_available() -> bool:
    """Return ``True`` when the Loopty Native-C and BBQ AOT helpers are ready."""
    return bool(native_c_available() and bbq_aot_helpers_available())


def bbq_fast_backend_info() -> dict[str, Any]:
    """Return sanitized metadata describing the active Loopty/AOT backend."""
    return bbq_aot_helpers_info()


def _set_bbq_omp_threads(nt: int) -> None:
    """Configure OpenMP thread count for compiled Loopty/AOT execution."""
    if nt > 0:
        aot = load_bbq_aot_helpers()
        if (
            aot is not None
            and "set_omp_threads_bbq_c" in aot.external_function_names
        ):
            aot["set_omp_threads_bbq_c"](int(nt))


def _loopty_bbq_l2p_add_f64(
    n_balls: int,
    m_b: int,
    n_modes: int,
    reg_mats: np.ndarray,
    loc_coeffs: np.ndarray,
    out: np.ndarray,
    nt: int,
) -> None:
    """Accumulate real ball local expansions via Loopty Native-C."""
    if n_balls <= 0 or m_b <= 0 or n_modes <= 0:
        return
    par = int(nt) != 1 and n_balls >= 2
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("bbq_l2p_add_real", "<f8", parallel=par)
    kern(
        reg_mats=np.ascontiguousarray(reg_mats, dtype=np.float64).reshape(
            n_balls, m_b, n_modes
        ),
        loc_coeffs=np.ascontiguousarray(loc_coeffs, dtype=np.float64).reshape(
            n_balls, n_modes
        ),
        out=out.reshape(n_balls, m_b),
    )


def _loopty_bbq_l2p_add_c128(
    n_balls: int,
    m_b: int,
    n_modes: int,
    reg_mats: np.ndarray,
    loc_r: np.ndarray,
    loc_i: np.ndarray,
    out_r: np.ndarray,
    out_i: np.ndarray,
    nt: int,
) -> None:
    """Accumulate complex ball local expansions via Loopty Native-C."""
    if n_balls <= 0 or m_b <= 0 or n_modes <= 0:
        return
    par = int(nt) != 1 and n_balls >= 2
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("bbq_l2p_add_complex", "<f8", parallel=par)
    kern(
        reg_mats=np.ascontiguousarray(reg_mats, dtype=np.float64).reshape(
            n_balls, m_b, n_modes
        ),
        loc_re=np.ascontiguousarray(loc_r, dtype=np.float64).reshape(
            n_balls, n_modes
        ),
        loc_im=np.ascontiguousarray(loc_i, dtype=np.float64).reshape(
            n_balls, n_modes
        ),
        out_re=out_r.reshape(n_balls, m_b),
        out_im=out_i.reshape(n_balls, m_b),
    )


def _loopty_octree_m2l_apply_mats_f64(
    n_tgt_boxes: int,
    n_modes: int,
    tgt_ptr: np.ndarray,
    pair_src: np.ndarray,
    pair_grp: np.ndarray,
    t_mats: np.ndarray,
    mult_in: np.ndarray,
    loc_out: np.ndarray,
    nt: int,
) -> None:
    """Apply precomputed real octree M2L matrices via Loopty Native-C."""
    if n_tgt_boxes <= 0 or pair_src.size == 0 or n_modes <= 0:
        return
    par = int(nt) != 1 and n_tgt_boxes >= 2
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("octree_m2l_apply_mats", "<f8", parallel=par)
    kern(
        pair_src=_make_bbq_rows(tgt_ptr, pair_src),
        pair_grp=_make_bbq_rows(tgt_ptr, pair_grp),
        t_mats=np.ascontiguousarray(t_mats, dtype=np.float64).reshape(
            -1, n_modes, n_modes
        ),
        mult_in=np.ascontiguousarray(mult_in, dtype=np.float64).reshape(
            -1, n_modes
        ),
        loc_out=loc_out.reshape(n_tgt_boxes, n_modes),
    )


def _loopty_octree_m2l_apply_mats_c128(
    n_tgt_boxes: int,
    n_modes: int,
    tgt_ptr: np.ndarray,
    pair_src: np.ndarray,
    pair_grp: np.ndarray,
    t_re: np.ndarray,
    t_im: np.ndarray,
    mult_r: np.ndarray,
    mult_i: np.ndarray,
    loc_r: np.ndarray,
    loc_i: np.ndarray,
    nt: int,
) -> None:
    """Apply precomputed complex octree M2L matrices via Loopty Native-C."""
    if n_tgt_boxes <= 0 or pair_src.size == 0 or n_modes <= 0:
        return
    par = int(nt) != 1 and n_tgt_boxes >= 2
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("octree_m2l_apply_mats", "<c16", parallel=par)
    kern(
        pair_src=_make_bbq_rows(tgt_ptr, pair_src),
        pair_grp=_make_bbq_rows(tgt_ptr, pair_grp),
        t_mats_re=np.ascontiguousarray(t_re, dtype=np.float64).reshape(
            -1, n_modes, n_modes
        ),
        t_mats_im=np.ascontiguousarray(t_im, dtype=np.float64).reshape(
            -1, n_modes, n_modes
        ),
        mult_in_re=np.ascontiguousarray(mult_r, dtype=np.float64).reshape(
            -1, n_modes
        ),
        mult_in_im=np.ascontiguousarray(mult_i, dtype=np.float64).reshape(
            -1, n_modes
        ),
        loc_out_re=loc_r.reshape(n_tgt_boxes, n_modes),
        loc_out_im=loc_i.reshape(n_tgt_boxes, n_modes),
    )


def _loopty_bbq_smooth_rows_apply_f64(
    n_panels: int,
    n_b: int,
    m_src: int,
    kernel_code: int,
    param: float,
    beta_dl: float,
    gamma_sl: float,
    task_ptr: np.ndarray,
    task_tgt_local: np.ndarray,
    task_src_panel: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    snx: np.ndarray,
    sny: np.ndarray,
    snz: np.ndarray,
    sw: np.ndarray,
    out: np.ndarray,
    keval_count_out: np.ndarray,
    nt: int,
) -> None:
    """Apply real smooth quadrature rows via Loopty Native-C."""
    if n_panels <= 0 or task_tgt_local.size == 0 or m_src <= 0:
        return
    par = int(nt) != 1 and n_panels >= 4
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel(
        "bbq_smooth_rows_apply_real",
        "<f8",
        parallel=par,
        is_yukawa=(int(kernel_code) == 1),
    )
    kern(
        task_tgt_local=_make_bbq_rows(task_ptr, task_tgt_local),
        task_src_panel=_make_bbq_rows(task_ptr, task_src_panel),
        tx=np.ascontiguousarray(tx, dtype=np.float64).reshape(n_panels, n_b),
        ty=np.ascontiguousarray(ty, dtype=np.float64).reshape(n_panels, n_b),
        tz=np.ascontiguousarray(tz, dtype=np.float64).reshape(n_panels, n_b),
        sx=np.ascontiguousarray(sx, dtype=np.float64).reshape(n_panels, m_src),
        sy=np.ascontiguousarray(sy, dtype=np.float64).reshape(n_panels, m_src),
        sz=np.ascontiguousarray(sz, dtype=np.float64).reshape(n_panels, m_src),
        snx=np.ascontiguousarray(snx, dtype=np.float64).reshape(n_panels, m_src),
        sny=np.ascontiguousarray(sny, dtype=np.float64).reshape(n_panels, m_src),
        snz=np.ascontiguousarray(snz, dtype=np.float64).reshape(n_panels, m_src),
        sw=np.ascontiguousarray(sw, dtype=np.float64).reshape(n_panels, m_src),
        param=float(param),
        beta_dl=float(beta_dl),
        gamma_sl=float(gamma_sl),
        out=out.reshape(n_panels, n_b),
    )
    keval_count_out[0] += int(task_tgt_local.size) * int(m_src)


def _loopty_bbq_smooth_rows_apply_c128(
    n_panels: int,
    n_b: int,
    m_src: int,
    param: float,
    beta_r: float,
    beta_i: float,
    gamma_r: float,
    gamma_i: float,
    task_ptr: np.ndarray,
    task_tgt_local: np.ndarray,
    task_src_panel: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    snx: np.ndarray,
    sny: np.ndarray,
    snz: np.ndarray,
    sw_r: np.ndarray,
    sw_i: np.ndarray,
    out_r: np.ndarray,
    out_i: np.ndarray,
    keval_count_out: np.ndarray,
    nt: int,
) -> None:
    """Apply complex Helmholtz smooth quadrature rows via Loopty Native-C."""
    if n_panels <= 0 or task_tgt_local.size == 0 or m_src <= 0:
        return
    par = int(nt) != 1 and n_panels >= 4
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("bbq_smooth_rows_apply_helmholtz", "<f8", parallel=par)
    kern(
        task_tgt_local=_make_bbq_rows(task_ptr, task_tgt_local),
        task_src_panel=_make_bbq_rows(task_ptr, task_src_panel),
        tx=np.ascontiguousarray(tx, dtype=np.float64).reshape(n_panels, n_b),
        ty=np.ascontiguousarray(ty, dtype=np.float64).reshape(n_panels, n_b),
        tz=np.ascontiguousarray(tz, dtype=np.float64).reshape(n_panels, n_b),
        sx=np.ascontiguousarray(sx, dtype=np.float64).reshape(n_panels, m_src),
        sy=np.ascontiguousarray(sy, dtype=np.float64).reshape(n_panels, m_src),
        sz=np.ascontiguousarray(sz, dtype=np.float64).reshape(n_panels, m_src),
        snx=np.ascontiguousarray(snx, dtype=np.float64).reshape(n_panels, m_src),
        sny=np.ascontiguousarray(sny, dtype=np.float64).reshape(n_panels, m_src),
        snz=np.ascontiguousarray(snz, dtype=np.float64).reshape(n_panels, m_src),
        sw_re=np.ascontiguousarray(sw_r, dtype=np.float64).reshape(n_panels, m_src),
        sw_im=np.ascontiguousarray(sw_i, dtype=np.float64).reshape(n_panels, m_src),
        param=float(param),
        beta_re=float(beta_r),
        beta_im=float(beta_i),
        gamma_re=float(gamma_r),
        gamma_im=float(gamma_i),
        out_re=out_r.reshape(n_panels, n_b),
        out_im=out_i.reshape(n_panels, n_b),
    )
    keval_count_out[0] += int(task_tgt_local.size) * int(m_src)
