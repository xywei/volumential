# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
# pyright: reportInvalidTypeArguments=false
# pyright: reportUnboundVariable=false, reportUndefinedVariable=false
# ruff: noqa: F821
"""GPU OpenCL / CUDA L1- and ``__local``-Resident Clenshaw :math:`T_L` M2L.

Implements target-box-tiled, direction-tiled Loopty GPU kernels and checked
OpenCL / CUDA schedules for Rokhlin's diagonal translation operator
:math:`T_L(\\hat{\\mathbf{s}}_j \\cdot \\hat{\\mathbf{d}}_c)` using the exact
15-radius (3D) or 7-radius (2D) Hankel coefficient table:

- **1 work-group per ``(target_tile, dir_block)``**: each work-group owns
  ``BT`` disjoint target box-channel slots (``Distinct[Fin[n_out_box]]``) and
  ``WG_DIR`` contiguous :math:`S^{d-1}` direction lanes mapped to ``l.0``,
  giving **zero atomics**, **zero race conditions**, and **zero strided global
  reads or writes**.
- **Register-resident 2-step Clenshaw & ``__local``-resident tables**:
  - ``rokhlin_clenshaw_m2l_gpu_local_kernel`` (``stage_table_local=True``):
    stages the full 15-radius (3D) or 7-radius (2D) Hankel coefficient table
    (``7.7-40.0 KB``) plus ``a_rev`` and ``d_rev`` into GPU ``__local``
    shared memory once per work-group (**1 barrier total**, zero barriers
    inside loops), while running the 2-step alternating Clenshaw recurrence
    (``b0r, b1r, b0i, b1i``) purely in scalar GPU registers (**0 B** shared
    window overhead, **0 B** stack spills).
  - ``rokhlin_clenshaw_m2l_gpu_stream_kernel`` (``stage_table_local=False``):
    stages ``a_rev`` and ``d_rev`` in ``__local`` (``0.5-4.0 KB``, maximum SM
    occupancy on 48 KiB SMEM GPUs and arbitrary :math:`k H`), runs the 2-step
    Clenshaw recurrence and unrolled ``BT``-box target accumulators
    (``acc_r, acc_i``) purely in scalar registers (single global store per
    target box), and broadcasts the tiny 15-radius Hankel table from GPU
    read-only L1 / ``__constant`` cache (**1 barrier total**, zero strided
    reads/writes).
- **Context-cached ``.compiled(queue.context).checking_once(...)``**: compiled
  OpenCL programs are cached per context in a :class:`weakref.WeakKeyDictionary`
  with static-index contracts verified once per upload (zero per-launch D2H
  overhead).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal
from weakref import WeakKeyDictionary

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Real,
    Schedule,
    dims,
    emit_code,
    kernel,
    let,
    scratch,
)

from volumential._runtime.device import inner_opencl_context
from volumential.fmm.wideband_fmm.clenshaw_m2l import CousinGroupedM2LPlan
from volumential.fmm.wideband_fmm.signature_grid import (
    RokhlinCoefficientTable,
    SignatureGrid,
)


GPUTarget = Literal["opencl", "cuda"]

#: Supported compile-time ``N_ELL`` shared-memory buckets (multiples of 32).
GPU_CLENSHAW_FP64_ELL_BUCKETS: tuple[int, ...] = (32, 64, 96, 128, 160)
GPU_CLENSHAW_FP32_ELL_BUCKETS: tuple[int, ...] = (32, 64, 96, 128, 192, 256, 320)
GPU_CLENSHAW_STREAM_ELL_BUCKETS: tuple[int, ...] = (
    32,
    64,
    96,
    128,
    160,
    192,
    256,
    384,
    512,
)

#: Default GPU target-box tile width (boxes amortized per Clenshaw synthesis).
DEFAULT_GPU_TILE_SIZE: int = 4

#: Default GPU work-group direction block width.
DEFAULT_GPU_WG_DIR: int = 128

(
    _n_blk_g,
    _n_tile_g,
    _n_ic_g,
    _n_batch_g,
    _n_box_g,
    _n_out_box_g,
    _n_rad_g,
) = dims("n_blk_g n_tile_g n_ic_g n_batch_g n_box_g n_out_box_g n_rad_g")
_T_cl_g = DType("T_cl_g", default=Real, kind="floating")


# ---------------------------------------------------------------------------
# 1. Symbolic Loopty GPU @kernel Specifications (Zero-Ragged Dense Tiles)
# ---------------------------------------------------------------------------


@kernel
def rokhlin_clenshaw_m2l_gpu_local_kernel(
    sx: Arr[Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    sy: Arr[Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    sz: Arr[Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    c_rev_re: Arr[Fin[N_RAD], Fin[2], Fin[N_HALF], _T_cl_g],
    c_rev_im: Arr[Fin[N_RAD], Fin[2], Fin[N_HALF], _T_cl_g],
    a_rev: Arr[Fin[2], Fin[N_HALF], _T_cl_g],
    d_rev: Arr[Fin[2], Fin[N_HALF], _T_cl_g],
    tr_batch_id: Arr[Fin[_n_tile_g], Fin[N_RAD], Fin[_n_ic_g], Fin[_n_batch_g]],
    batch_dx: Arr[Fin[_n_batch_g], _T_cl_g],
    batch_dy: Arr[Fin[_n_batch_g], _T_cl_g],
    batch_dz: Arr[Fin[_n_batch_g], _T_cl_g],
    batch_src: Arr[Fin[_n_batch_g], Fin[BT], Fin[_n_box_g]],
    batch_mask: Arr[Fin[_n_batch_g], Fin[BT], _T_cl_g],
    tile_tgt: Arr[Fin[_n_tile_g], Fin[BT], Distinct[Fin[_n_out_box_g]]],
    src_re: Arr[Fin[_n_box_g], Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    src_im: Arr[Fin[_n_box_g], Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    out_re: Arr[Fin[_n_out_box_g], Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    out_im: Arr[Fin[_n_out_box_g], Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    *,
    BT: Const[int] = 4,  # noqa: N803
    WG_DIR: Const[int] = 128,  # noqa: N803
    N_RAD: Const[int] = 15,  # noqa: N803
    N_HALF: Const[int] = 48,  # noqa: N803
):
    """GPU ``__local``-resident 15/7-radius box-tiled Clenshaw :math:`T_L` M2L.

    Stages the entire 15-radius (3D) or 7-radius (2D) Hankel coefficient table
    and Clenshaw recurrence arrays into GPU ``__local`` shared memory once per
    work-group (1 barrier total), evaluates :math:`T_L(\\hat{\\mathbf{s}}_j
    \\cdot \\hat{\\mathbf{d}}_c)` in 4 scalar registers (``b0r, b1r, b0i, b1i``)
    with zero private-array spills, and amortizes each synthesized strip across
    ``BT`` disjoint target box-channel slots at 100% coalesced unit stride.
    """
    c_re_s = scratch((tile_tgt.dom, sx.dom, N_RAD, 2, N_HALF), dtype=_T_cl_g)
    c_im_s = scratch((tile_tgt.dom, sx.dom, N_RAD, 2, N_HALF), dtype=_T_cl_g)
    a_s = scratch((tile_tgt.dom, sx.dom, 2, N_HALF), dtype=_T_cl_g)
    d_s = scratch((tile_tgt.dom, sx.dom, 2, N_HALF), dtype=_T_cl_g)
    b0r = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, N_RAD, _n_ic_g, N_HALF + 1),
        dtype=_T_cl_g,
    )
    b1r = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, N_RAD, _n_ic_g, N_HALF + 1),
        dtype=_T_cl_g,
    )
    b0i = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, N_RAD, _n_ic_g, N_HALF + 1),
        dtype=_T_cl_g,
    )
    b1i = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, N_RAD, _n_ic_g, N_HALF + 1),
        dtype=_T_cl_g,
    )

    for tb in tile_tgt.dom:
        for jb in sx.dom:
            for rq0 in c_rev_re.dom:
                for p0 in c_rev_re.dom[rq0]:
                    for kl in c_rev_re.dom[rq0, p0]:
                        c_re_s[tb, jb, rq0, p0, kl] = c_rev_re[rq0, p0, kl]
                        c_im_s[tb, jb, rq0, p0, kl] = c_rev_im[rq0, p0, kl]
            for pa in a_rev.dom:
                for ka in a_rev.dom[pa]:
                    a_s[tb, jb, pa, ka] = a_rev[pa, ka]
                    d_s[tb, jb, pa, ka] = d_rev[pa, ka]
            for jl in sx.dom[jb]:
                for lt0 in tile_tgt.dom[tb]:
                    t0 = tile_tgt[tb, lt0]
                    out_re[t0, jb, jl] = 0.0
                    out_im[t0, jb, jl] = 0.0
                for rq in c_rev_re.dom:
                    for ic in tr_batch_id.dom[tb, rq]:
                        bid = tr_batch_id[tb, rq, ic]
                        mu = let(
                            sx[jb, jl] * batch_dx[bid]
                            + sy[jb, jl] * batch_dy[bid]
                            + sz[jb, jl] * batch_dz[bid]
                        )
                        b0r[tb, jb, jl, rq, ic, 0] = 0.0
                        b1r[tb, jb, jl, rq, ic, 0] = 0.0
                        b0i[tb, jb, jl, rq, ic, 0] = 0.0
                        b1i[tb, jb, jl, rq, ic, 0] = 0.0
                        for kh in a_rev.dom[0]:
                            b0r[tb, jb, jl, rq, ic, kh + 1] = (
                                c_re_s[tb, jb, rq, 0, kh]
                                + (a_s[tb, jb, 0, kh] * mu)
                                * b1r[tb, jb, jl, rq, ic, kh]
                                - d_s[tb, jb, 0, kh]
                                * b0r[tb, jb, jl, rq, ic, kh]
                            )
                            b0i[tb, jb, jl, rq, ic, kh + 1] = (
                                c_im_s[tb, jb, rq, 0, kh]
                                + (a_s[tb, jb, 0, kh] * mu)
                                * b1i[tb, jb, jl, rq, ic, kh]
                                - d_s[tb, jb, 0, kh]
                                * b0i[tb, jb, jl, rq, ic, kh]
                            )
                            b1r[tb, jb, jl, rq, ic, kh + 1] = (
                                c_re_s[tb, jb, rq, 1, kh]
                                + (a_s[tb, jb, 1, kh] * mu)
                                * b0r[tb, jb, jl, rq, ic, kh + 1]
                                - d_s[tb, jb, 1, kh]
                                * b1r[tb, jb, jl, rq, ic, kh]
                            )
                            b1i[tb, jb, jl, rq, ic, kh + 1] = (
                                c_im_s[tb, jb, rq, 1, kh]
                                + (a_s[tb, jb, 1, kh] * mu)
                                * b0i[tb, jb, jl, rq, ic, kh + 1]
                                - d_s[tb, jb, 1, kh]
                                * b1i[tb, jb, jl, rq, ic, kh]
                            )
                        for lt1 in batch_src.dom[bid]:
                            t_g = tile_tgt[tb, lt1]
                            s = batch_src[bid, lt1]
                            out_re[t_g, jb, jl] += batch_mask[bid, lt1] * (
                                b1r[tb, jb, jl, rq, ic, N_HALF]
                                * src_re[s, jb, jl]
                                - b1i[tb, jb, jl, rq, ic, N_HALF]
                                * src_im[s, jb, jl]
                            )
                            out_im[t_g, jb, jl] += batch_mask[bid, lt1] * (
                                b1r[tb, jb, jl, rq, ic, N_HALF]
                                * src_im[s, jb, jl]
                                + b1i[tb, jb, jl, rq, ic, N_HALF]
                                * src_re[s, jb, jl]
                            )


@kernel
def rokhlin_clenshaw_m2l_gpu_stream_kernel(
    sx: Arr[Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    sy: Arr[Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    sz: Arr[Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    c_rev_re: Arr[Fin[_n_rad_g], Fin[2], Fin[N_HALF], _T_cl_g],
    c_rev_im: Arr[Fin[_n_rad_g], Fin[2], Fin[N_HALF], _T_cl_g],
    a_rev: Arr[Fin[2], Fin[N_HALF], _T_cl_g],
    d_rev: Arr[Fin[2], Fin[N_HALF], _T_cl_g],
    tile_batch_id: Arr[Fin[_n_tile_g], Fin[_n_ic_g], Fin[_n_batch_g]],
    tile_batch_rad: Arr[Fin[_n_tile_g], Fin[_n_ic_g], Fin[_n_rad_g]],
    batch_dx: Arr[Fin[_n_batch_g], _T_cl_g],
    batch_dy: Arr[Fin[_n_batch_g], _T_cl_g],
    batch_dz: Arr[Fin[_n_batch_g], _T_cl_g],
    batch_src: Arr[Fin[_n_batch_g], Fin[BT], Fin[_n_box_g]],
    batch_mask: Arr[Fin[_n_batch_g], Fin[BT], _T_cl_g],
    tile_tgt: Arr[Fin[_n_tile_g], Fin[BT], Distinct[Fin[_n_out_box_g]]],
    src_re: Arr[Fin[_n_box_g], Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    src_im: Arr[Fin[_n_box_g], Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    out_re: Arr[Fin[_n_out_box_g], Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    out_im: Arr[Fin[_n_out_box_g], Fin[_n_blk_g], Fin[WG_DIR], _T_cl_g],
    *,
    BT: Const[int] = 4,  # noqa: N803
    WG_DIR: Const[int] = 128,  # noqa: N803
    N_HALF: Const[int] = 48,  # noqa: N803
):
    """High-occupancy register-resident GPU Clenshaw :math:`T_L` M2L kernel.

    Stages ``(a_rev, d_rev)`` in GPU ``__local`` memory (``0.5-4.0 KB``),
    runs the 2-step alternating Clenshaw recurrence (``b0r, b1r, b0i, b1i``)
    and unrolled ``BT``-box target accumulators (``acc_r, acc_i``) purely in
    scalar registers (single global store per target box), and broadcasts the
    15-radius Hankel table from GPU read-only L1 / ``__constant`` cache with
    1 barrier total and zero strided global reads or writes.
    """
    a_s = scratch((tile_tgt.dom, sx.dom, 2, N_HALF), dtype=_T_cl_g)
    d_s = scratch((tile_tgt.dom, sx.dom, 2, N_HALF), dtype=_T_cl_g)
    acc_r = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, _n_ic_g + 1, BT), dtype=_T_cl_g
    )
    acc_i = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, _n_ic_g + 1, BT), dtype=_T_cl_g
    )
    b0r = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, _n_ic_g, N_HALF + 1), dtype=_T_cl_g
    )
    b1r = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, _n_ic_g, N_HALF + 1), dtype=_T_cl_g
    )
    b0i = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, _n_ic_g, N_HALF + 1), dtype=_T_cl_g
    )
    b1i = scratch(
        (tile_tgt.dom, sx.dom, WG_DIR, _n_ic_g, N_HALF + 1), dtype=_T_cl_g
    )

    for tb in tile_tgt.dom:
        for jb in sx.dom:
            for pa in a_rev.dom:
                for ka in a_rev.dom[pa]:
                    a_s[tb, jb, pa, ka] = a_rev[pa, ka]
                    d_s[tb, jb, pa, ka] = d_rev[pa, ka]
            for jl in sx.dom[jb]:
                for lt0 in tile_tgt.dom[tb]:
                    acc_r[tb, jb, jl, 0, lt0] = 0.0
                    acc_i[tb, jb, jl, 0, lt0] = 0.0
                for ic in tile_batch_id.dom[tb]:
                    bid = tile_batch_id[tb, ic]
                    rad = tile_batch_rad[tb, ic]
                    mu = let(
                        sx[jb, jl] * batch_dx[bid]
                        + sy[jb, jl] * batch_dy[bid]
                        + sz[jb, jl] * batch_dz[bid]
                    )
                    b0r[tb, jb, jl, ic, 0] = 0.0
                    b1r[tb, jb, jl, ic, 0] = 0.0
                    b0i[tb, jb, jl, ic, 0] = 0.0
                    b1i[tb, jb, jl, ic, 0] = 0.0
                    for kh in a_rev.dom[0]:
                        b0r[tb, jb, jl, ic, kh + 1] = (
                            c_rev_re[rad, 0, kh]
                            + (a_s[tb, jb, 0, kh] * mu)
                            * b1r[tb, jb, jl, ic, kh]
                            - d_s[tb, jb, 0, kh] * b0r[tb, jb, jl, ic, kh]
                        )
                        b0i[tb, jb, jl, ic, kh + 1] = (
                            c_rev_im[rad, 0, kh]
                            + (a_s[tb, jb, 0, kh] * mu)
                            * b1i[tb, jb, jl, ic, kh]
                            - d_s[tb, jb, 0, kh] * b0i[tb, jb, jl, ic, kh]
                        )
                        b1r[tb, jb, jl, ic, kh + 1] = (
                            c_rev_re[rad, 1, kh]
                            + (a_s[tb, jb, 1, kh] * mu)
                            * b0r[tb, jb, jl, ic, kh + 1]
                            - d_s[tb, jb, 1, kh] * b1r[tb, jb, jl, ic, kh]
                        )
                        b1i[tb, jb, jl, ic, kh + 1] = (
                            c_rev_im[rad, 1, kh]
                            + (a_s[tb, jb, 1, kh] * mu)
                            * b0i[tb, jb, jl, ic, kh + 1]
                            - d_s[tb, jb, 1, kh] * b1i[tb, jb, jl, ic, kh]
                        )
                    for lt1 in batch_src.dom[bid]:
                        s = batch_src[bid, lt1]
                        acc_r[tb, jb, jl, ic + 1, lt1] = acc_r[
                            tb, jb, jl, ic, lt1
                        ] + batch_mask[bid, lt1] * (
                            b1r[tb, jb, jl, ic, N_HALF] * src_re[s, jb, jl]
                            - b1i[tb, jb, jl, ic, N_HALF] * src_im[s, jb, jl]
                        )
                        acc_i[tb, jb, jl, ic + 1, lt1] = acc_i[
                            tb, jb, jl, ic, lt1
                        ] + batch_mask[bid, lt1] * (
                            b1r[tb, jb, jl, ic, N_HALF] * src_im[s, jb, jl]
                            + b1i[tb, jb, jl, ic, N_HALF] * src_re[s, jb, jl]
                        )
                for lt2 in tile_tgt.dom[tb]:
                    t_out = tile_tgt[tb, lt2]
                    out_re[t_out, jb, jl] = acc_r[tb, jb, jl, _n_ic_g, lt2]
                    out_im[t_out, jb, jl] = acc_i[tb, jb, jl, _n_ic_g, lt2]


# ---------------------------------------------------------------------------
# 2. Checked OpenCL & CUDA Schedules
# ---------------------------------------------------------------------------


def select_gpu_ell_bucket(
    n_ell: int,
    dtype: Any = np.float64,
    *,
    n_rad: int = 15,
    wg_dir: int = DEFAULT_GPU_WG_DIR,
    max_local_bytes: int = 48 * 1024,
) -> int | None:
    """Return the smallest ``__local`` ``N_ELL`` bucket fitting ``max_local_bytes``.

    Returns ``None`` if ``n_ell`` exceeds the ``__local`` table budget, in which
    case the read-only-cache streaming kernel is selected.
    """
    dt = np.dtype(dtype)
    buckets = (
        GPU_CLENSHAW_FP64_ELL_BUCKETS
        if dt.itemsize >= 8
        else GPU_CLENSHAW_FP32_ELL_BUCKETS
    )
    _ = wg_dir
    for cap in buckets:
        if cap < n_ell:
            continue
        table_bytes = (2 * n_rad + 2) * cap * dt.itemsize
        if table_bytes <= max_local_bytes:
            return cap
    return None


def select_gpu_stream_ell_bucket(n_ell: int) -> int:
    """Return the smallest compile-time ``N_ELL`` bucket for the stream kernel."""
    for cap in GPU_CLENSHAW_STREAM_ELL_BUCKETS:
        if cap >= n_ell:
            return cap
    return ((int(n_ell) + 63) // 64) * 64


@lru_cache(maxsize=128)
def clenshaw_m2l_gpu_schedule(
    *,
    dtype: Any = np.float64,
    target: GPUTarget = "opencl",
    n_rad: int = 15,
    n_ell_cap: int = 96,
    stage_table_local: bool = True,
    tile_size: int = DEFAULT_GPU_TILE_SIZE,
    wg_dir: int = DEFAULT_GPU_WG_DIR,
    device_kind: Literal["gpu", "cpu"] = "gpu",
) -> Schedule:
    """Build a checked OpenCL or CUDA ``Schedule`` for Clenshaw :math:`T_L` M2L.

    :param dtype: Floating-point precision (``np.float64`` or ``np.float32``).
    :param target: Loopty target backend (``"opencl"`` or ``"cuda"``).
    :param n_rad: Canonical unique-radius count (``15`` in 3D, ``7`` in 2D).
    :param n_ell_cap: Compile-time ``N_ELL`` bucket capacity (left-zero-padded).
    :param stage_table_local: If ``True``, stage the full 15/7-radius Hankel
        table in ``__local`` memory; if ``False``, stage ``a_rev/d_rev`` and
        the 3-slot Clenshaw window in ``__local`` while reading the 15-radius
        Hankel table from GPU read-only L1 / ``__constant`` cache.
    :param tile_size: Target boxes amortized per work-group tile (default ``4``).
    :param wg_dir: Contiguous direction lanes per work-group (default ``128``).
    :param device_kind: ``"gpu"`` (maps ``l.0`` across ``wg_dir``) or ``"cpu"``
        (serial work-group items).
    :returns: Verified :class:`loopty.Schedule` with ``0 REFUTED`` ISL facts.
    """
    dt = np.dtype(dtype)
    if target not in ("opencl", "cuda"):
        raise ValueError(f"target must be 'opencl' or 'cuda', got {target!r}")
    if n_rad not in (7, 15):
        raise ValueError(f"n_rad must be 15 (3D) or 7 (2D), got {n_rad}")
    if tile_size < 1:
        raise ValueError(f"tile_size must be >= 1, got {tile_size}")
    if wg_dir < 1:
        raise ValueError(f"wg_dir must be >= 1, got {wg_dir}")
    if n_ell_cap < 2 or (n_ell_cap & 1):
        raise ValueError(f"n_ell_cap must be an even integer >= 2, got {n_ell_cap}")
    n_half = int(n_ell_cap) // 2

    if stage_table_local:
        k = rokhlin_clenshaw_m2l_gpu_local_kernel.specialize(
            T_cl_g=dt,
            BT=int(tile_size),
            WG_DIR=int(wg_dir),
            N_RAD=int(n_rad),
            N_HALF=n_half,
        )
        sched = (
            Schedule(k, target=target)
            .contract(
                k.c_re_s, lambda tb, jb, rq, p, kl: (rq, p, kl), memory="local"
            )
            .contract(
                k.c_im_s, lambda tb, jb, rq, p, kl: (rq, p, kl), memory="local"
            )
            .contract(k.a_s, lambda tb, jb, p, ka: (p, ka), memory="local")
            .contract(k.d_s, lambda tb, jb, p, ka: (p, ka), memory="local")
            .contract(
                k.b0r, lambda tb, jb, jl, rq, ic, idx: (0,), memory="private"
            )
            .contract(
                k.b1r, lambda tb, jb, jl, rq, ic, idx: (0,), memory="private"
            )
            .contract(
                k.b0i, lambda tb, jb, jl, rq, ic, idx: (0,), memory="private"
            )
            .contract(
                k.b1i, lambda tb, jb, jl, rq, ic, idx: (0,), memory="private"
            )
            .unroll(k.lt0)
            .unroll(k.lt1)
        )
        if device_kind == "cpu":
            return sched.on_groups(k.jb, axis=0).on_groups(k.tb, axis=1)
        return (
            sched.split(k.kl, int(wg_dir))
            .split(k.ka, int(wg_dir))
            .on_groups(k.jb, axis=0)
            .on_groups(k.tb, axis=1)
            .on_items(k.kl.inner, k.ka.inner, k.jl, axis=0)
        )

    k_s = rokhlin_clenshaw_m2l_gpu_stream_kernel.specialize(
        T_cl_g=dt,
        BT=int(tile_size),
        WG_DIR=int(wg_dir),
        N_HALF=n_half,
    )
    sched_s = (
        Schedule(k_s, target=target)
        .contract(k_s.a_s, lambda tb, jb, p, ka: (p, ka), memory="local")
        .contract(k_s.d_s, lambda tb, jb, p, ka: (p, ka), memory="local")
        .contract(
            k_s.acc_r, lambda tb, jb, jl, ic, lt: (lt,), memory="private"
        )
        .contract(
            k_s.acc_i, lambda tb, jb, jl, ic, lt: (lt,), memory="private"
        )
        .contract(
            k_s.b0r, lambda tb, jb, jl, ic, idx: (0,), memory="private"
        )
        .contract(
            k_s.b1r, lambda tb, jb, jl, ic, idx: (0,), memory="private"
        )
        .contract(
            k_s.b0i, lambda tb, jb, jl, ic, idx: (0,), memory="private"
        )
        .contract(
            k_s.b1i, lambda tb, jb, jl, ic, idx: (0,), memory="private"
        )
        .unroll(k_s.lt0)
        .unroll(k_s.lt1)
        .unroll(k_s.lt2)
    )
    if device_kind == "cpu":
        return sched_s.on_groups(k_s.jb, axis=0).on_groups(k_s.tb, axis=1)
    return (
        sched_s.split(k_s.ka, int(wg_dir))
        .on_groups(k_s.jb, axis=0)
        .on_groups(k_s.tb, axis=1)
        .on_items(k_s.ka.inner, k_s.jl, axis=0)
    )


def emit_clenshaw_m2l_cuda_source(
    *,
    dtype: Any = np.float64,
    n_rad: int = 15,
    n_ell_cap: int = 96,
    stage_table_local: bool = True,
    tile_size: int = DEFAULT_GPU_TILE_SIZE,
    wg_dir: int = DEFAULT_GPU_WG_DIR,
) -> str:
    """Emit compilable CUDA C++ source for the GPU Clenshaw :math:`T_L` M2L."""
    sched = clenshaw_m2l_gpu_schedule(
        dtype=dtype,
        target="cuda",
        n_rad=n_rad,
        n_ell_cap=n_ell_cap,
        stage_table_local=stage_table_local,
        tile_size=tile_size,
        wg_dir=wg_dir,
    )
    return str(emit_code(sched))


def all_wideband_gpu_schedules() -> list[tuple[str, Schedule]]:
    """Return canonical ``(name, Schedule)`` pairs for OpenCL & CUDA CI gates."""
    configs: tuple[tuple[str, GPUTarget, np.dtype[Any], int, bool], ...] = (
        (
            "clenshaw_m2l_gpu_local_opencl_float64_r15_l96",
            "opencl",
            np.dtype(np.float64),
            96,
            True,
        ),
        (
            "clenshaw_m2l_gpu_local_cuda_float64_r15_l96",
            "cuda",
            np.dtype(np.float64),
            96,
            True,
        ),
        (
            "clenshaw_m2l_gpu_stream_opencl_float64_r15_l192",
            "opencl",
            np.dtype(np.float64),
            192,
            False,
        ),
        (
            "clenshaw_m2l_gpu_stream_cuda_float32_r15_l192",
            "cuda",
            np.dtype(np.float32),
            192,
            False,
        ),
    )
    return [
        (
            name,
            clenshaw_m2l_gpu_schedule(
                dtype=dt,
                target=target,
                n_rad=15,
                n_ell_cap=cap,
                stage_table_local=stage_local,
                tile_size=DEFAULT_GPU_TILE_SIZE,
                wg_dir=DEFAULT_GPU_WG_DIR,
            ),
        )
        for name, target, dt, cap, stage_local in configs
    ]


# ---------------------------------------------------------------------------
# 3. Target-Box-Tiled GPU Plan Builder & Context-Cached OpenCL Executor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUClenshawM2LPlan:
    """Target-box-tiled, radius-sorted List-2 plan for GPU Clenshaw M2L.

    Slot ``0`` of ``batch_*`` is reserved as a zero-masked dummy batch so every
    target tile pads cleanly to dense ``(n_tiles, max_ic)`` (for the streaming
    kernel) and ``(n_tiles, n_rad, max_ic_per_rad)`` (for the ``__local``
    15-radius kernel) with zero data-dependent ragged branches.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar n_rad: Canonical unique-radius count (``15`` in 3D, ``7`` in 2D).
    :ivar n_slots: Active box-channel slots (``n_boxes * n_channels``).
    :ivar n_out_slots: Padded output slot count (``n_tiles * tile_size``).
    :ivar tile_size: Target boxes amortized per tile (``BT``).
    :ivar n_tiles: Number of target-box tiles.
    :ivar n_batches: Active radius-grouped cousin mini-batches (excluding slot 0).
    :ivar tile_batch_id: Dense ``(n_tiles, max_ic)`` batch IDs (``int32``).
    :ivar tile_batch_rad: Dense ``(n_tiles, max_ic)`` radius indices in
        ``0..n_rad - 1`` (``int32``).
    :ivar tr_batch_id: Dense ``(n_tiles, n_rad, max_ic_rad)`` batch IDs.
    :ivar batch_rad: Radius index ``(n_batches + 1,)`` in ``0..n_rad - 1``.
    :ivar batch_dx: Cousin unit :math:`x`-directions ``(n_batches + 1,)``.
    :ivar batch_dy: Cousin unit :math:`y`-directions ``(n_batches + 1,)``.
    :ivar batch_dz: Cousin unit :math:`z`-directions ``(n_batches + 1,)``.
    :ivar batch_src: Source slots ``(n_batches + 1, tile_size)`` (``int32``).
    :ivar batch_mask: Active masks ``(n_batches + 1, tile_size)`` in ``{0, 1}``.
    :ivar tile_tgt: Disjoint target slot map ``(n_tiles, tile_size)`` (``int32``).
    """

    dim: int
    n_rad: int
    n_slots: int
    n_out_slots: int
    tile_size: int
    n_tiles: int
    n_batches: int
    tile_batch_id: np.ndarray
    tile_batch_rad: np.ndarray
    tr_batch_id: np.ndarray
    batch_rad: np.ndarray
    batch_dx: np.ndarray
    batch_dy: np.ndarray
    batch_dz: np.ndarray
    batch_src: np.ndarray
    batch_mask: np.ndarray
    tile_tgt: np.ndarray


def build_gpu_clenshaw_m2l_plan(
    plan: CousinGroupedM2LPlan,
    *,
    tile_size: int = DEFAULT_GPU_TILE_SIZE,
) -> GPUClenshawM2LPlan:
    """Convert any :class:`CousinGroupedM2LPlan` into a race-free GPU tile plan.

    Groups all pairs targeting box-channel slots ``[tb * BT, (tb + 1) * BT)``
    by ``(tb, cousin_rad[c], c)``, packing up to ``BT`` targets per Clenshaw
    evaluation and cleanly splitting repeated ``(c, tgt)`` pairs (if any exist
    in synthetic plans) across additional batches with exact parity.
    """
    bt = int(tile_size)
    if bt < 1:
        raise ValueError(f"tile_size must be >= 1, got {tile_size}")
    n_rad = 15 if plan.dim == 3 else 7
    n_slots = int(plan.n_boxes * plan.n_channels)
    if n_slots == 0 or plan.n_channel_pairs == 0 or plan.n_active_cousins == 0:
        n_tiles = (n_slots + bt - 1) // bt if n_slots > 0 else 0
        n_out = n_tiles * bt
        return GPUClenshawM2LPlan(
            dim=plan.dim,
            n_rad=n_rad,
            n_slots=n_slots,
            n_out_slots=n_out,
            tile_size=bt,
            n_tiles=n_tiles,
            n_batches=0,
            tile_batch_id=np.zeros((n_tiles, 0), dtype=np.int32),
            tile_batch_rad=np.zeros((n_tiles, 0), dtype=np.int32),
            tr_batch_id=np.zeros((n_tiles, n_rad, 0), dtype=np.int32),
            batch_rad=np.zeros((1,), dtype=np.int32),
            batch_dx=np.zeros((1,), dtype=np.float64),
            batch_dy=np.zeros((1,), dtype=np.float64),
            batch_dz=np.zeros((1,), dtype=np.float64),
            batch_src=np.zeros((1, bt), dtype=np.int32),
            batch_mask=np.zeros((1, bt), dtype=np.float64),
            tile_tgt=np.arange(n_out, dtype=np.int32).reshape(n_tiles, bt),
        )

    n_tiles = (n_slots + bt - 1) // bt
    n_out = n_tiles * bt
    tile_tgt = np.arange(n_out, dtype=np.int32).reshape(n_tiles, bt)

    # Expand cousin index per channel pair (vectorized).
    counts_c = np.diff(plan.cousin_ptr).astype(np.int64)
    pair_c = np.repeat(np.arange(plan.n_active_cousins, dtype=np.int32), counts_c)
    pair_rad = plan.cousin_rad[pair_c]
    pair_tb = plan.pair_tgt // bt
    pair_lt = plan.pair_tgt - pair_tb * bt
    pair_tr = pair_tb.astype(np.int64) * n_rad + pair_rad.astype(np.int64)

    # Sort all pairs lexicographically by (tr, c, lt) so identical (tr, c) runs
    # are contiguous and duplicate lt entries (synthetic plans) sit adjacent.
    key_tr_c_lt = (
        (pair_tr * (plan.n_active_cousins + 1) + pair_c.astype(np.int64)) * bt
        + pair_lt.astype(np.int64)
    )
    order = np.argsort(key_tr_c_lt, kind="mergesort")
    s_tr = pair_tr[order]
    s_c = pair_c[order]
    s_lt = pair_lt[order]
    s_src = plan.pair_src[order]

    n_p = int(s_src.shape[0])
    key_triple = key_tr_c_lt[order]
    same_prev = np.empty(n_p, dtype=np.bool_)
    same_prev[0] = False
    same_prev[1:] = key_triple[1:] == key_triple[:-1]

    if not np.any(same_prev):
        key_batch = s_tr * (plan.n_active_cousins + 1) + s_c.astype(np.int64)
        new_batch = np.empty(n_p, dtype=np.bool_)
        new_batch[0] = True
        new_batch[1:] = key_batch[1:] != key_batch[:-1]
        batch_starts = np.nonzero(new_batch)[0]
        n_batches = int(batch_starts.shape[0])
        batch_of_pair = np.cumsum(new_batch, dtype=np.int64) - 1
        b_tr = s_tr[batch_starts]
        b_c = s_c[batch_starts]
    else:
        mult = np.zeros(n_p, dtype=np.int64)
        run = 0
        for idx in range(1, n_p):
            if same_prev[idx]:
                run += 1
                mult[idx] = run
            else:
                run = 0
        max_m = int(np.max(mult)) + 1
        key_batch = (
            s_tr * (plan.n_active_cousins + 1) + s_c.astype(np.int64)
        ) * max_m + mult
        ord2 = np.argsort(key_batch, kind="mergesort")
        s_tr = s_tr[ord2]
        s_c = s_c[ord2]
        s_lt = s_lt[ord2]
        s_src = s_src[ord2]
        key_batch = key_batch[ord2]
        new_batch = np.empty(n_p, dtype=np.bool_)
        new_batch[0] = True
        new_batch[1:] = key_batch[1:] != key_batch[:-1]
        batch_starts = np.nonzero(new_batch)[0]
        n_batches = int(batch_starts.shape[0])
        batch_of_pair = np.cumsum(new_batch, dtype=np.int64) - 1
        b_tr = s_tr[batch_starts]
        b_c = s_c[batch_starts]

    # Slot 0 is reserved as a zero-masked dummy batch for dense padding.
    batch_src = np.zeros((n_batches + 1, bt), dtype=np.int32)
    batch_mask = np.zeros((n_batches + 1, bt), dtype=np.float64)
    batch_src[batch_of_pair + 1, s_lt] = s_src
    batch_mask[batch_of_pair + 1, s_lt] = 1.0

    batch_rad = np.zeros((n_batches + 1,), dtype=np.int32)
    batch_dx = np.zeros((n_batches + 1,), dtype=np.float64)
    batch_dy = np.zeros((n_batches + 1,), dtype=np.float64)
    batch_dz = np.zeros((n_batches + 1,), dtype=np.float64)
    batch_rad[1:] = plan.cousin_rad[b_c].astype(np.int32, copy=False)
    batch_dx[1:] = plan.dx[b_c]
    batch_dy[1:] = plan.dy[b_c]
    batch_dz[1:] = plan.dz[b_c]

    # Build dense (n_tiles, max_ic) index table (sorted by radius within each tile).
    b_tb = b_tr // n_rad
    tb_counts = np.bincount(b_tb, minlength=n_tiles).astype(np.int32)
    max_ic = int(np.max(tb_counts)) if n_tiles > 0 else 0
    tile_batch_id = np.zeros((n_tiles, max_ic), dtype=np.int32)
    tb_ptr = np.zeros((n_tiles + 1,), dtype=np.int32)
    np.cumsum(tb_counts, out=tb_ptr[1:])
    if n_batches > 0 and max_ic > 0:
        b_ids = np.arange(1, n_batches + 1, dtype=np.int32)
        local_pos = np.arange(n_batches, dtype=np.int32) - tb_ptr[b_tb]
        tile_batch_id[b_tb, local_pos] = b_ids
    tile_batch_rad = np.ascontiguousarray(batch_rad[tile_batch_id], dtype=np.int32)

    # Build dense (n_tiles, n_rad, max_ic_rad) table for __local-staged kernel.
    tr_counts = np.bincount(b_tr, minlength=n_tiles * n_rad).astype(np.int32)
    max_ic_r = int(np.max(tr_counts)) if tr_counts.size > 0 else 0
    tr_batch_id = np.zeros((n_tiles, n_rad, max_ic_r), dtype=np.int32)
    tr_ptr = np.zeros((n_tiles * n_rad + 1,), dtype=np.int32)
    np.cumsum(tr_counts, out=tr_ptr[1:])
    if n_batches > 0 and max_ic_r > 0:
        b_ids = np.arange(1, n_batches + 1, dtype=np.int32)
        b_rq = b_tr - b_tb * n_rad
        local_rpos = np.arange(n_batches, dtype=np.int32) - tr_ptr[b_tr]
        tr_batch_id[b_tb, b_rq, local_rpos] = b_ids

    return GPUClenshawM2LPlan(
        dim=plan.dim,
        n_rad=n_rad,
        n_slots=n_slots,
        n_out_slots=n_out,
        tile_size=bt,
        n_tiles=n_tiles,
        n_batches=n_batches,
        tile_batch_id=tile_batch_id,
        tile_batch_rad=tile_batch_rad,
        tr_batch_id=tr_batch_id,
        batch_rad=batch_rad,
        batch_dx=batch_dx,
        batch_dy=batch_dy,
        batch_dz=batch_dz,
        batch_src=batch_src,
        batch_mask=batch_mask,
        tile_tgt=tile_tgt,
    )


def _pad_clenshaw_coeffs_left(
    coeff_table: RokhlinCoefficientTable,
    n_ell_cap: int,
    dt: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Left-pad reversed Clenshaw arrays and split into even/odd ``(2, N_HALF)``.

    Leading zeros leave the backward Clenshaw state at ``(0, 0)`` until the
    active coefficients begin, preserving bit-for-bit identical evaluation in
    the 2-step scalar-register recurrence.
    """
    n_rad, n_ell = coeff_table.c_rev_re.shape
    pad = n_ell_cap - n_ell
    if pad < 0:
        raise ValueError(f"n_ell={n_ell} exceeds n_ell_cap={n_ell_cap}")
    if n_ell_cap & 1:
        raise ValueError(f"n_ell_cap must be even, got {n_ell_cap}")
    c_re = np.zeros((n_rad, n_ell_cap), dtype=dt)
    c_im = np.zeros((n_rad, n_ell_cap), dtype=dt)
    a_r = np.zeros((n_ell_cap,), dtype=dt)
    d_r = np.zeros((n_ell_cap,), dtype=dt)
    c_re[:, pad:] = coeff_table.c_rev_re.astype(dt, copy=False)
    c_im[:, pad:] = coeff_table.c_rev_im.astype(dt, copy=False)
    a_r[pad:] = coeff_table.a_rev.astype(dt, copy=False)
    d_r[pad:] = coeff_table.d_rev.astype(dt, copy=False)
    n_half = n_ell_cap // 2
    c_re_2 = np.ascontiguousarray(
        np.stack([c_re[:, 0::2], c_re[:, 1::2]], axis=1).reshape(n_rad, 2, n_half),
        dtype=dt,
    )
    c_im_2 = np.ascontiguousarray(
        np.stack([c_im[:, 0::2], c_im[:, 1::2]], axis=1).reshape(n_rad, 2, n_half),
        dtype=dt,
    )
    a_2 = np.ascontiguousarray(
        np.stack([a_r[0::2], a_r[1::2]], axis=0).reshape(2, n_half), dtype=dt
    )
    d_2 = np.ascontiguousarray(
        np.stack([d_r[0::2], d_r[1::2]], axis=0).reshape(2, n_half), dtype=dt
    )
    return c_re_2, c_im_2, a_2, d_2


def _pack_grid_for_wg(
    grid: SignatureGrid,
    wg_dir: int,
    dt: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Pack unit-sphere direction vectors into ``(n_blk_gpu, wg_dir)`` blocks."""
    n_blk = (grid.n_dir + wg_dir - 1) // wg_dir
    n_pad = n_blk * wg_dir
    sx = np.zeros((n_pad,), dtype=dt)
    sy = np.zeros((n_pad,), dtype=dt)
    sz = np.zeros((n_pad,), dtype=dt)
    sx[: grid.n_dir] = grid.sx.astype(dt, copy=False)
    sy[: grid.n_dir] = grid.sy.astype(dt, copy=False)
    sz[: grid.n_dir] = grid.sz.astype(dt, copy=False)
    return (
        sx.reshape(n_blk, wg_dir),
        sy.reshape(n_blk, wg_dir),
        sz.reshape(n_blk, wg_dir),
        n_blk,
    )


def pack_signatures_gpu_split(
    sig: np.ndarray,
    grid: SignatureGrid,
    *,
    wg_dir: int = DEFAULT_GPU_WG_DIR,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack complex signatures ``(n_slots, n_dir)`` into
    ``(n_slots, n_blk, wg_dir)``."""
    dt = np.dtype(dtype)
    n_slots = int(sig.shape[0])
    n_blk = (grid.n_dir + wg_dir - 1) // wg_dir
    n_pad = n_blk * wg_dir
    re = np.zeros((n_slots, n_pad), dtype=dt)
    im = np.zeros((n_slots, n_pad), dtype=dt)
    re[:, : grid.n_dir] = np.real(sig).astype(dt, copy=False)
    im[:, : grid.n_dir] = np.imag(sig).astype(dt, copy=False)
    return re.reshape(n_slots, n_blk, wg_dir), im.reshape(n_slots, n_blk, wg_dir)


def unpack_signatures_gpu_split(
    re: np.ndarray,
    im: np.ndarray,
    grid: SignatureGrid,
    *,
    n_slots: int | None = None,
) -> np.ndarray:
    """Unpack ``(n_out_slots, n_blk, wg_dir)`` split arrays to ``complex128``."""
    ns = int(re.shape[0]) if n_slots is None else int(n_slots)
    re_flat = re[:ns].reshape(ns, -1)[:, : grid.n_dir].astype(np.float64, copy=False)
    im_flat = im[:ns].reshape(ns, -1)[:, : grid.n_dir].astype(np.float64, copy=False)
    return np.ascontiguousarray(re_flat + 1j * im_flat, dtype=np.complex128)


# Context-keyed compiled OpenCL program cache (WeakKeyDictionary avoids leaks).
_GPU_CLENSHAW_CL_CACHE: WeakKeyDictionary[Any, dict[tuple[Any, ...], Any]] = (
    WeakKeyDictionary()
)


def clear_wideband_gpu_cache() -> None:
    """Clear compiled OpenCL caches and cached GPU schedules."""
    _GPU_CLENSHAW_CL_CACHE.clear()
    clenshaw_m2l_gpu_schedule.cache_clear()


def _select_device_wg_dir(queue: Any, requested_wg_dir: int) -> int:
    """Clamp ``wg_dir`` to device ``max_work_group_size`` (power of two >= 16)."""
    dev = getattr(queue, "device", None)
    max_wg = int(getattr(dev, "max_work_group_size", requested_wg_dir))
    max_wi = getattr(dev, "max_work_item_sizes", None)
    max_wi0 = int(max_wi[0]) if max_wi and len(max_wi) >= 1 else max_wg
    cap = min(max_wg, max_wi0)
    wg = int(requested_wg_dir)
    while wg > cap and wg > 16:
        wg //= 2
    return max(1, min(wg, cap))


def get_compiled_clenshaw_m2l_opencl(
    queue: Any,
    *,
    dtype: Any = np.float64,
    n_rad: int = 15,
    n_ell_cap: int = 96,
    stage_table_local: bool = True,
    tile_size: int = DEFAULT_GPU_TILE_SIZE,
    wg_dir: int = DEFAULT_GPU_WG_DIR,
) -> Any:
    """Return context-cached ``.compiled(queue.context).checking_once(...)`` kernel.

    Static index contracts are verified once per device-array identity via
    ``.checking_once(...)`` so warm launches incur zero D2H validation
    round-trips.
    """
    dt = np.dtype(dtype)
    ctx_cache = _GPU_CLENSHAW_CL_CACHE.setdefault(queue.context, {})
    key = (
        dt.str,
        int(n_rad),
        int(n_ell_cap),
        bool(stage_table_local),
        int(tile_size),
        int(wg_dir),
    )
    comp = ctx_cache.get(key)
    if comp is None:
        sched = clenshaw_m2l_gpu_schedule(
            dtype=dt,
            target="opencl",
            n_rad=n_rad,
            n_ell_cap=n_ell_cap,
            stage_table_local=stage_table_local,
            tile_size=tile_size,
            wg_dir=wg_dir,
            device_kind="gpu",
        )
        inner_ctx = inner_opencl_context(queue.context)
        if stage_table_local:
            comp = sched.compiled(inner_ctx).checking_once(
                "tr_batch_id", "batch_src", "tile_tgt"
            )
        else:
            comp = sched.compiled(inner_ctx).checking_once(
                "tile_batch_id", "tile_batch_rad", "batch_src", "tile_tgt"
            )
        ctx_cache[key] = comp
    return comp


@dataclass(frozen=True)
class OpenCLClenshawM2LDeviceState:
    """Device-resident buffers for repeated zero-upload OpenCL Clenshaw M2L runs."""

    ctx: Any
    dtype: np.dtype[Any]
    wg_dir: int
    n_blk: int
    n_rad: int
    n_ell_cap: int
    stage_table_local: bool
    tile_size: int
    n_slots: int
    n_out_slots: int
    n_batches: int
    sx_dev: Any
    sy_dev: Any
    sz_dev: Any
    c_rev_re_dev: Any
    c_rev_im_dev: Any
    a_rev_dev: Any
    d_rev_dev: Any
    tile_batch_id_dev: Any
    tile_batch_rad_dev: Any
    tr_batch_id_dev: Any
    batch_rad_dev: Any
    batch_dx_dev: Any
    batch_dy_dev: Any
    batch_dz_dev: Any
    batch_src_dev: Any
    batch_mask_dev: Any
    tile_tgt_dev: Any


def upload_clenshaw_m2l_opencl_state(
    queue: Any,
    gpu_plan: GPUClenshawM2LPlan,
    grid: SignatureGrid,
    coeff_table: RokhlinCoefficientTable,
    *,
    dtype: Any = np.float64,
    wg_dir: int = DEFAULT_GPU_WG_DIR,
    stage_table_local: bool | None = None,
) -> OpenCLClenshawM2LDeviceState:
    """Upload grid, 15/7-radius Hankel table, and tile plan to an OpenCL queue."""
    import pyopencl.array as cla

    dt = np.dtype(dtype)
    eff_wg = _select_device_wg_dir(queue, wg_dir)
    dev = getattr(queue, "device", None)
    max_local = int(getattr(dev, "local_mem_size", 48 * 1024))
    local_budget = min(max_local, 48 * 1024)
    n_ell = int(coeff_table.bandwidth) + 1

    if stage_table_local is False:
        use_local = False
        n_ell_cap = select_gpu_stream_ell_bucket(n_ell)
    else:
        local_cap = select_gpu_ell_bucket(
            n_ell,
            dt,
            n_rad=gpu_plan.n_rad,
            wg_dir=eff_wg,
            max_local_bytes=local_budget,
        )
        if local_cap is not None:
            use_local = True
            n_ell_cap = local_cap
        else:
            use_local = False
            n_ell_cap = select_gpu_stream_ell_bucket(n_ell)

    sx_h, sy_h, sz_h, n_blk = _pack_grid_for_wg(grid, eff_wg, dt)
    c_re_h, c_im_h, a_h, d_h = _pad_clenshaw_coeffs_left(coeff_table, n_ell_cap, dt)

    return OpenCLClenshawM2LDeviceState(
        ctx=queue.context,
        dtype=dt,
        wg_dir=eff_wg,
        n_blk=n_blk,
        n_rad=gpu_plan.n_rad,
        n_ell_cap=n_ell_cap,
        stage_table_local=use_local,
        tile_size=gpu_plan.tile_size,
        n_slots=gpu_plan.n_slots,
        n_out_slots=gpu_plan.n_out_slots,
        n_batches=gpu_plan.n_batches,
        sx_dev=cla.to_device(queue, sx_h),
        sy_dev=cla.to_device(queue, sy_h),
        sz_dev=cla.to_device(queue, sz_h),
        c_rev_re_dev=cla.to_device(queue, c_re_h),
        c_rev_im_dev=cla.to_device(queue, c_im_h),
        a_rev_dev=cla.to_device(queue, a_h),
        d_rev_dev=cla.to_device(queue, d_h),
        tile_batch_id_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.tile_batch_id, dtype=np.int32)
        ),
        tile_batch_rad_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.tile_batch_rad, dtype=np.int32)
        ),
        tr_batch_id_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.tr_batch_id, dtype=np.int32)
        ),
        batch_rad_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.batch_rad, dtype=np.int32)
        ),
        batch_dx_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.batch_dx, dtype=dt)
        ),
        batch_dy_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.batch_dy, dtype=dt)
        ),
        batch_dz_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.batch_dz, dtype=dt)
        ),
        batch_src_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.batch_src, dtype=np.int32)
        ),
        batch_mask_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.batch_mask, dtype=dt)
        ),
        tile_tgt_dev=cla.to_device(
            queue, np.ascontiguousarray(gpu_plan.tile_tgt, dtype=np.int32)
        ),
    )


def run_clenshaw_m2l_opencl_device(
    queue: Any,
    state: OpenCLClenshawM2LDeviceState,
    src_re_dev: Any,
    src_im_dev: Any,
    out_re_dev: Any,
    out_im_dev: Any,
    *,
    wait_for: Any = None,
) -> Any:
    """Launch context-cached OpenCL Clenshaw :math:`T_L` M2L on device arrays."""
    import pyopencl as cl

    if state.n_slots == 0 or state.n_batches == 0:
        out_re_dev.fill(0)
        out_im_dev.fill(0)
        return cl.enqueue_marker(queue, wait_for=list(wait_for or ()))

    comp = get_compiled_clenshaw_m2l_opencl(
        queue,
        dtype=state.dtype,
        n_rad=state.n_rad,
        n_ell_cap=state.n_ell_cap,
        stage_table_local=state.stage_table_local,
        tile_size=state.tile_size,
        wg_dir=state.wg_dir,
    )
    common_kwargs = {
        "sx": state.sx_dev,
        "sy": state.sy_dev,
        "sz": state.sz_dev,
        "c_rev_re": state.c_rev_re_dev,
        "c_rev_im": state.c_rev_im_dev,
        "a_rev": state.a_rev_dev,
        "d_rev": state.d_rev_dev,
        "batch_dx": state.batch_dx_dev,
        "batch_dy": state.batch_dy_dev,
        "batch_dz": state.batch_dz_dev,
        "batch_src": state.batch_src_dev,
        "batch_mask": state.batch_mask_dev,
        "tile_tgt": state.tile_tgt_dev,
        "src_re": src_re_dev,
        "src_im": src_im_dev,
        "out_re": out_re_dev,
        "out_im": out_im_dev,
    }
    if state.stage_table_local:
        return comp.launch(
            queue,
            wait_for=list(wait_for) if wait_for else None,
            auto_events=True,
            tr_batch_id=state.tr_batch_id_dev,
            **common_kwargs,
        )
    return comp.launch(
        queue,
        wait_for=list(wait_for) if wait_for else None,
        auto_events=True,
        tile_batch_id=state.tile_batch_id_dev,
        tile_batch_rad=state.tile_batch_rad_dev,
        **common_kwargs,
    )


def _default_opencl_queue() -> Any:
    """Create a non-interactive OpenCL command queue honoring ``PYOPENCL_CTX``."""
    import pyopencl as cl

    ctx = cl.create_some_context(interactive=False)
    return cl.CommandQueue(ctx)


def run_clenshaw_m2l_opencl(
    plan: CousinGroupedM2LPlan,
    grid: SignatureGrid,
    coeff_table: RokhlinCoefficientTable,
    multipoles: np.ndarray,
    *,
    queue: Any | None = None,
    dtype: Any = np.float64,
    tile_size: int = DEFAULT_GPU_TILE_SIZE,
    wg_dir: int = DEFAULT_GPU_WG_DIR,
    stage_table_local: bool | None = None,
    apply_quadrature_weights: bool = False,
    gpu_plan: GPUClenshawM2LPlan | None = None,
    device_state: OpenCLClenshawM2LDeviceState | None = None,
) -> np.ndarray:
    """Run ``__local``-resident Clenshaw :math:`T_L` M2L on OpenCL (GPU or PoCL).

    Accepts complex signatures ``(n_boxes, n_dir)`` or
    ``(n_boxes, n_channels, n_dir)`` and returns the same shape in
    ``complex128``.  Passing pre-uploaded ``device_state`` amortizes all host
    transfers across repeated evaluations.
    """
    import pyopencl.array as cla

    orig_shape = multipoles.shape
    if multipoles.ndim == 3:
        n_b, n_ch, n_d = multipoles.shape
        if n_ch != plan.n_channels:
            raise ValueError(
                f"multipoles has {n_ch} channels, but plan has {plan.n_channels}"
            )
        flat = multipoles.reshape(n_b * n_ch, n_d)
    elif multipoles.ndim == 2:
        flat = multipoles
    else:
        raise ValueError(f"Expected 2D or 3D multipoles, got {multipoles.shape}")

    if flat.shape[0] == 0 or plan.n_channel_pairs == 0 or plan.n_active_cousins == 0:
        return np.zeros(orig_shape, dtype=np.complex128)

    q = _default_opencl_queue() if queue is None else queue
    dt = np.dtype(dtype)

    if device_state is None:
        gplan = (
            build_gpu_clenshaw_m2l_plan(plan, tile_size=tile_size)
            if gpu_plan is None
            else gpu_plan
        )
        state = upload_clenshaw_m2l_opencl_state(
            q,
            gplan,
            grid,
            coeff_table,
            dtype=dt,
            wg_dir=wg_dir,
            stage_table_local=stage_table_local,
        )
    else:
        state = device_state

    src_re_h, src_im_h = pack_signatures_gpu_split(
        flat, grid, wg_dir=state.wg_dir, dtype=state.dtype
    )
    src_re_d = cla.to_device(q, src_re_h)
    src_im_d = cla.to_device(q, src_im_h)
    out_re_d = cla.empty(
        q, (state.n_out_slots, state.n_blk, state.wg_dir), dtype=state.dtype
    )
    out_im_d = cla.empty(
        q, (state.n_out_slots, state.n_blk, state.wg_dir), dtype=state.dtype
    )

    evt = run_clenshaw_m2l_opencl_device(
        q, state, src_re_d, src_im_d, out_re_d, out_im_d
    )
    evt.wait()
    out_re_h = out_re_d.get(queue=q)
    out_im_h = out_im_d.get(queue=q)
    out = unpack_signatures_gpu_split(
        out_re_h, out_im_h, grid, n_slots=state.n_slots
    )
    if apply_quadrature_weights:
        out *= grid.weights[None, :]
    return out.reshape(orig_shape)


def gpu_m2l_local_memory_bytes(
    n_ell_cap: int | None,
    *,
    dtype: Any = np.float64,
    n_rad: int = 15,
    wg_dir: int = DEFAULT_GPU_WG_DIR,
    stage_table_local: bool = True,
) -> int:
    """Return exact GPU ``__local`` memory footprint in bytes for a schedule."""
    _ = wg_dir
    dt = np.dtype(dtype)
    if n_ell_cap is None:
        return 0
    if stage_table_local:
        return (2 * int(n_rad) + 2) * int(n_ell_cap) * dt.itemsize
    return 2 * int(n_ell_cap) * dt.itemsize


def gpu_projected_h200_fp64_tflops(
    measured_gflops: float,
    measured_device_peak_fp64_gflops: float,
    *,
    h200_peak_fp64_gflops: float = 33500.0,
) -> float:
    """Project H200 FP64 TFLOP/s by preserving measured peak-compute efficiency."""
    if measured_device_peak_fp64_gflops <= 0.0:
        return 0.0
    eff = max(
        0.0,
        min(1.0, float(measured_gflops) / float(measured_device_peak_fp64_gflops)),
    )
    return float(eff * h200_peak_fp64_gflops * 1e-3)


__all__ = [
    "DEFAULT_GPU_TILE_SIZE",
    "DEFAULT_GPU_WG_DIR",
    "GPU_CLENSHAW_FP32_ELL_BUCKETS",
    "GPU_CLENSHAW_FP64_ELL_BUCKETS",
    "GPU_CLENSHAW_STREAM_ELL_BUCKETS",
    "GPUClenshawM2LPlan",
    "GPUTarget",
    "OpenCLClenshawM2LDeviceState",
    "all_wideband_gpu_schedules",
    "build_gpu_clenshaw_m2l_plan",
    "clear_wideband_gpu_cache",
    "clenshaw_m2l_gpu_schedule",
    "emit_clenshaw_m2l_cuda_source",
    "get_compiled_clenshaw_m2l_opencl",
    "gpu_m2l_local_memory_bytes",
    "gpu_projected_h200_fp64_tflops",
    "pack_signatures_gpu_split",
    "rokhlin_clenshaw_m2l_gpu_local_kernel",
    "rokhlin_clenshaw_m2l_gpu_stream_kernel",
    "run_clenshaw_m2l_opencl",
    "run_clenshaw_m2l_opencl_device",
    "select_gpu_ell_bucket",
    "select_gpu_stream_ell_bucket",
    "unpack_signatures_gpu_split",
    "upload_clenshaw_m2l_opencl_state",
]
