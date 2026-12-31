# SPDX-License-Identifier: MIT
"""Public adaptive tree builder and direct O(N^2) evaluator."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm._helmholtz_3d import (
    _eval_helmholtz_3d_direct_c,
)
from volumential.fmm.adaptive_native_fmm._numpy_eval import _direct_eval_numpy
from volumential.fmm.adaptive_native_fmm.runtime import (
    _get_adaptive_aot_lib,
    _resolve_backend,
)
from volumential.fmm.adaptive_native_fmm.types import (
    AdaptiveKernelKind,
    KernelNormalization,
    _infer_coord_dtype,
    _kernel_scale,
    _normalize_densities,
    _resolve_output_dtype,
    _validate_kernel_params,
)
from volumential.tree.adaptive import (
    AdaptiveBackendMode,
    AdaptiveTree,
    build_adaptive_tree_numpy as _build_adaptive_tree_numpy,
)
from volumential.tree.geometry import (
    PointsLayout,
    compute_bounding_cube,
    normalize_points as _normalize_points,
)


def _build_empty_adaptive_tree(
    dim: int,
    src: np.ndarray,
    tgt: np.ndarray | None,
    *,
    backend: str,
) -> AdaptiveTree:
    """Construct a valid zero-box :class:`~volumential.tree.adaptive.AdaptiveTree`
    for empty inputs.
    """
    same = tgt is None
    n_src = int(src.shape[1])
    tgt_use = src if same else tgt
    assert tgt_use is not None
    n_tgt = int(tgt_use.shape[1])
    n_ch = 4 if dim == 2 else 8

    if n_src > 0:
        center, extent = compute_bounding_cube(
            src, None, pad_rel=1.0e-9, min_extent=1.0, axis=1
        )
    elif n_tgt > 0:
        center, extent = compute_bounding_cube(
            tgt_use, None, pad_rel=1.0e-9, min_extent=1.0, axis=1
        )
    else:
        center = np.zeros(dim, dtype=np.float64)
        extent = 1.0

    src_perm = np.arange(n_src, dtype=np.int32)
    src_inv = np.arange(n_src, dtype=np.int32)
    src_soa = np.ascontiguousarray(src, dtype=np.float64)
    if same:
        tgt_perm = src_perm
        tgt_inv = src_inv
        tgt_soa = src_soa
    else:
        tgt_perm = np.arange(n_tgt, dtype=np.int32)
        tgt_inv = np.arange(n_tgt, dtype=np.int32)
        tgt_soa = np.ascontiguousarray(tgt_use, dtype=np.float64)

    empty_i32 = np.zeros(0, dtype=np.int32)
    zero_offs = np.zeros(1, dtype=np.int32)
    return AdaptiveTree(
        dim=dim,
        same_src_tgt=same,
        n_src=n_src,
        n_tgt=n_tgt,
        n_boxes=0,
        n_leaves=0,
        max_depth=0,
        root_center=np.ascontiguousarray(center, dtype=np.float64),
        root_extent=float(extent),
        parent=empty_i32.copy(),
        level=empty_i32.copy(),
        children=np.zeros((0, n_ch), dtype=np.int32),
        is_leaf=np.zeros(0, dtype=np.uint8),
        coords_int=np.zeros((0, dim), dtype=np.int32),
        centers=np.zeros((0, dim), dtype=np.float64),
        level_box_starts=np.zeros(2, dtype=np.int32),
        leaf_boxes=empty_i32.copy(),
        src_start=empty_i32.copy(),
        src_end=empty_i32.copy(),
        tgt_start=empty_i32.copy(),
        tgt_end=empty_i32.copy(),
        src_perm=src_perm,
        src_inv_perm=src_inv,
        tgt_perm=tgt_perm,
        tgt_inv_perm=tgt_inv,
        src_soa=src_soa,
        tgt_soa=tgt_soa,
        list1_offsets=zero_offs.copy(),
        list1_boxes=empty_i32.copy(),
        list2_offsets=zero_offs.copy(),
        list2_boxes=empty_i32.copy(),
        list3_offsets=zero_offs.copy(),
        list3_boxes=empty_i32.copy(),
        list4_offsets=zero_offs.copy(),
        list4_boxes=empty_i32.copy(),
        tree_build_s=0.0,
        list_build_s=0.0,
        arena_bytes=0,
        backend=backend,
    )


def build_adaptive_tree(
    sources: Any,
    targets: Any | None = None,
    *,
    max_leaf_size: int = 80,
    max_level: int = 20,
    max_memory_bytes: int = 2 * 1024 * 1024 * 1024,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> AdaptiveTree:
    """Build a compiled AOT+OpenMP (or pure-NumPy fallback) adaptive 2D quadtree
    or 3D octree with exact List-1, List-2, List-3, and List-4 interaction lists.

    Parameters
    ----------
    sources:
        Source point coordinates of shape ``(dim, N_s)`` or ``(N_s, dim)``
        with ``dim in {2, 3}``. Empty arrays (``N_s == 0``) produce a valid
        zero-box :class:`~volumential.tree.adaptive.AdaptiveTree`.
    targets:
        Optional target point coordinates of shape ``(dim, N_t)`` or
        ``(N_t, dim)``. When ``None``, targets coincide with *sources*.
    max_leaf_size:
        Subdivision threshold (maximum sources or targets per leaf box).
    max_level:
        Maximum tree depth (``1 <= max_level <= 24``).
    max_memory_bytes:
        Explicit flat C arena memory budget in bytes. Exceeding this budget
        raises :class:`MemoryError`.
    backend:
        ``'auto'``, ``'c'``, or ``'numpy'``.
    layout:
        Coordinate layout selector (``'auto'``, ``'dxN'``, or ``'Nxd'``).

    Returns
    -------
    AdaptiveTree
        Flat-array adaptive tree with exact CSR List-1/2/3/4 interaction lists.
    """
    src, dim = _normalize_points(sources, layout=layout, name="sources")
    if src.size > 0 and not np.all(np.isfinite(src)):
        raise ValueError("sources must contain only finite coordinates")
    tgt: np.ndarray | None = None
    if targets is not None:
        tgt, _ = _normalize_points(targets, dim=dim, layout=layout, name="targets")
        if tgt.size > 0 and not np.all(np.isfinite(tgt)):
            raise ValueError("targets must contain only finite coordinates")

    if max_leaf_size < 1:
        raise ValueError(f"max_leaf_size must be >= 1, got {max_leaf_size!r}")
    if not (1 <= max_level <= 24):
        raise ValueError(f"max_level must lie in [1, 24], got {max_level!r}")

    resolved = _resolve_backend(backend)
    if src.shape[1] == 0 or (tgt is not None and tgt.shape[1] == 0):
        return _build_empty_adaptive_tree(dim, src, tgt, backend=resolved)

    center, extent = compute_bounding_cube(
        src, tgt, pad_rel=1.0e-9, min_extent=1.0, axis=1
    )

    if resolved == "numpy":
        return _build_adaptive_tree_numpy(
            dim, src, tgt, center, extent, int(max_leaf_size), int(max_level)
        )

    lib = _get_adaptive_aot_lib()
    same = tgt is None
    n_src = int(src.shape[1])
    n_tgt = n_src if same else int(tgt.shape[1])  # type: ignore[union-attr]
    sx = np.ascontiguousarray(src[0], dtype=np.float64)
    sy = np.ascontiguousarray(src[1], dtype=np.float64)
    sz = np.ascontiguousarray(src[2], dtype=np.float64) if dim == 3 else sx
    if same:
        tx, ty, tz = sx, sy, sz
    else:
        assert tgt is not None
        tx = np.ascontiguousarray(tgt[0], dtype=np.float64)
        ty = np.ascontiguousarray(tgt[1], dtype=np.float64)
        tz = np.ascontiguousarray(tgt[2], dtype=np.float64) if dim == 3 else tx

    handle_out = np.zeros(1, dtype=np.int64)
    rc = int(
        lib.adaptive_tree_build_handle(
            dim,
            n_src,
            n_tgt,
            1 if same else 0,
            sx,
            sy,
            sz,
            tx,
            ty,
            tz,
            float(center[0]),
            float(center[1]),
            float(center[2]) if dim == 3 else 0.0,
            float(extent),
            int(max_leaf_size),
            int(max_level),
            int(max_memory_bytes),
            handle_out,
        )
    )
    handle = int(handle_out[0])
    if rc != 0 or handle == 0:
        if rc == -2:
            raise MemoryError(
                f"Adaptive tree exceeded max_memory_bytes={max_memory_bytes}"
            )
        raise MemoryError("Failed to allocate host memory for adaptive tree")

    sizes_i32 = np.empty(7, dtype=np.int32)
    times_f64 = np.empty(2, dtype=np.float64)
    arena_bytes_arr = np.zeros(1, dtype=np.int64)
    lib.adaptive_tree_get_sizes(handle, sizes_i32, times_f64, arena_bytes_arr)
    nb, nl, md, nnz1, nnz2, nnz3, nnz4 = (int(v) for v in sizes_i32)
    n_ch = 4 if dim == 2 else 8

    parent = np.empty(nb, dtype=np.int32)
    level = np.empty(nb, dtype=np.int32)
    children = np.empty((nb, n_ch), dtype=np.int32)
    is_leaf_i32 = np.empty(nb, dtype=np.int32)
    coords_int = np.empty((nb, dim), dtype=np.int32)
    centers = np.empty((nb, dim), dtype=np.float64)
    level_box_starts = np.empty(md + 2, dtype=np.int32)
    leaf_boxes = np.empty(nl, dtype=np.int32)
    src_start = np.empty(nb, dtype=np.int32)
    src_end = np.empty(nb, dtype=np.int32)
    tgt_start = np.empty(nb, dtype=np.int32)
    tgt_end = np.empty(nb, dtype=np.int32)
    src_perm = np.empty(n_src, dtype=np.int32)
    src_inv_perm = np.empty(n_src, dtype=np.int32)
    src_soa = np.empty((dim, n_src), dtype=np.float64)
    if same:
        tgt_perm = src_perm
        tgt_inv_perm = src_inv_perm
        tgt_soa = src_soa
    else:
        tgt_perm = np.empty(n_tgt, dtype=np.int32)
        tgt_inv_perm = np.empty(n_tgt, dtype=np.int32)
        tgt_soa = np.empty((dim, n_tgt), dtype=np.float64)

    l1_offs = np.empty(nb + 1, dtype=np.int32)
    l1_boxes_buf = np.empty(max(1, nnz1), dtype=np.int32)
    l2_offs = np.empty(nb + 1, dtype=np.int32)
    l2_boxes_buf = np.empty(max(1, nnz2), dtype=np.int32)
    l3_offs = np.empty(nb + 1, dtype=np.int32)
    l3_boxes_buf = np.empty(max(1, nnz3), dtype=np.int32)
    l4_offs = np.empty(nb + 1, dtype=np.int32)
    l4_boxes_buf = np.empty(max(1, nnz4), dtype=np.int32)

    lib.adaptive_tree_export_and_free(
        handle,
        parent,
        level,
        children,
        is_leaf_i32,
        coords_int,
        centers,
        level_box_starts,
        leaf_boxes,
        src_start,
        src_end,
        tgt_start,
        tgt_end,
        src_perm,
        src_inv_perm,
        tgt_perm,
        tgt_inv_perm,
        src_soa,
        tgt_soa,
        l1_offs,
        l1_boxes_buf,
        l2_offs,
        l2_boxes_buf,
        l3_offs,
        l3_boxes_buf,
        l4_offs,
        l4_boxes_buf,
    )

    is_leaf = np.ascontiguousarray(is_leaf_i32.astype(np.uint8))
    l1_boxes = l1_boxes_buf[:nnz1] if nnz1 > 0 else np.empty(0, dtype=np.int32)
    l2_boxes = l2_boxes_buf[:nnz2] if nnz2 > 0 else np.empty(0, dtype=np.int32)
    l3_boxes = l3_boxes_buf[:nnz3] if nnz3 > 0 else np.empty(0, dtype=np.int32)
    l4_boxes = l4_boxes_buf[:nnz4] if nnz4 > 0 else np.empty(0, dtype=np.int32)

    return AdaptiveTree(
        dim=dim,
        same_src_tgt=same,
        n_src=n_src,
        n_tgt=n_tgt,
        n_boxes=nb,
        n_leaves=nl,
        max_depth=md,
        root_center=np.ascontiguousarray(center, dtype=np.float64),
        root_extent=float(extent),
        parent=parent,
        level=level,
        children=children,
        is_leaf=is_leaf,
        coords_int=coords_int,
        centers=centers,
        level_box_starts=level_box_starts,
        leaf_boxes=leaf_boxes,
        src_start=src_start,
        src_end=src_end,
        tgt_start=tgt_start,
        tgt_end=tgt_end,
        src_perm=src_perm,
        src_inv_perm=src_inv_perm,
        tgt_perm=tgt_perm,
        tgt_inv_perm=tgt_inv_perm,
        src_soa=src_soa,
        tgt_soa=tgt_soa,
        list1_offsets=l1_offs,
        list1_boxes=l1_boxes,
        list2_offsets=l2_offs,
        list2_boxes=l2_boxes,
        list3_offsets=l3_offs,
        list3_boxes=l3_boxes,
        list4_offsets=l4_offs,
        list4_boxes=l4_boxes,
        tree_build_s=float(times_f64[0]),
        list_build_s=float(times_f64[1]),
        arena_bytes=int(arena_bytes_arr[0]),
        backend="c",
    )


def adaptive_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    charges: Any | None = None,
    dipoles: Any | None = None,
    kernel: AdaptiveKernelKind = "laplace",
    kappa: float = 0.0,
    helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green",
    pg: int = 1,
    target_indices: Any | None = None,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
    dtype: Any | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact Loopty AOT (or NumPy fallback) 2D/3D direct summation.

    Supports 2D & 3D Laplace, Yukawa, and Helmholtz (real and complex
    wavenumbers with :math:`\\operatorname{Im} k \\ge 0`), ``sources == targets``
    and ``sources != targets``, empty point sets (``N = 0``), ``nd >= 1``,
    charges and/or dipoles, ``pg in {1, 2}``, ``float32`` / ``float64`` (and
    ``complex64`` / ``complex128`` for Helmholtz), and optional
    ``target_indices`` subsetting for fast ground-truth verification.
    """
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    kap_f, k_c = _validate_kernel_params(kernel, kappa, helmholtz_k)
    coord_dt = _infer_coord_dtype(sources, targets)
    out_dt = _resolve_output_dtype(
        kernel,
        explicit_dtype=dtype,
        coord_dtype=coord_dt,
        charges=charges,
        dipoles=dipoles,
    )
    src, dim = _normalize_points(sources, layout=layout, name="sources")
    if src.size > 0 and not np.all(np.isfinite(src)):
        raise ValueError("sources must contain only finite coordinates")
    tgt = (
        src
        if targets is None
        else _normalize_points(targets, dim=dim, layout=layout, name="targets")[0]
    )
    if targets is not None and tgt.size > 0 and not np.all(np.isfinite(tgt)):
        raise ValueError("targets must contain only finite coordinates")
    if target_indices is not None:
        idx_raw = np.asarray(target_indices)
        if idx_raw.dtype == np.bool_:
            tgt = np.ascontiguousarray(tgt[:, idx_raw], dtype=np.float64)
        else:
            idx = np.asarray(idx_raw, dtype=np.int64)
            tgt = np.ascontiguousarray(tgt[:, idx], dtype=np.float64)

    is_cplx = kernel == "helmholtz"
    q_in, d_in, nd, squeezed = _normalize_densities(
        dim, int(src.shape[1]), charges, dipoles, is_complex=is_cplx
    )
    sc = _kernel_scale(dim, kernel, normalization)
    resolved = _resolve_backend(backend)
    n_src = int(src.shape[1])
    n_tgt = int(tgt.shape[1])

    if n_src == 0 or n_tgt == 0:
        pot = np.zeros((nd, n_tgt), dtype=out_dt)
        grad = np.zeros((nd, dim, n_tgt), dtype=out_dt) if pg == 2 else None
        if squeezed:
            pot = pot[0]
            if grad is not None:
                grad = grad[0]
        return pot, grad

    if resolved == "numpy":
        pot, grad = _direct_eval_numpy(
            dim,
            src,
            tgt,
            q_in,
            d_in,
            kernel,
            kap_f,
            k_c,
            sc,
            pg,
        )
    elif dim == 3 and kernel == "helmholtz":
        pot, grad = _eval_helmholtz_3d_direct_c(
            src,
            tgt,
            q_in,
            d_in,
            helmholtz_k=k_c,
            scale=sc,
            pg=pg,
        )
    else:
        lib = _get_adaptive_aot_lib()
        has_chg = 1 if q_in is not None else 0
        has_dip = 1 if d_in is not None else 0
        w_chg = 1.0 if has_chg else 0.0
        w_dip = 1.0 if has_dip else 0.0
        z_src = np.zeros(n_src, dtype=np.float64)
        dummy_f = np.zeros(1, dtype=np.float64)

        if dim == 2:
            sx = np.ascontiguousarray(src[0], dtype=np.float64)
            sy = np.ascontiguousarray(src[1], dtype=np.float64)
            tx = np.ascontiguousarray(tgt[0], dtype=np.float64)
            ty = np.ascontiguousarray(tgt[1], dtype=np.float64)
            if kernel == "laplace":
                pot = np.zeros((nd, n_tgt), dtype=np.float64)
                grad = (
                    np.zeros((nd, 2, n_tgt), dtype=np.float64)
                    if pg == 2
                    else None
                )
                for d in range(nd):
                    qd = q_in[d] if q_in is not None else z_src
                    dxd = d_in[d, 0] if d_in is not None else z_src
                    dyd = d_in[d, 1] if d_in is not None else z_src
                    gxd = (
                        grad[d, 0]
                        if (pg == 2 and grad is not None)
                        else np.zeros(n_tgt, dtype=np.float64)
                    )
                    gyd = (
                        grad[d, 1]
                        if (pg == 2 and grad is not None)
                        else np.zeros(n_tgt, dtype=np.float64)
                    )
                    lib.adaptive_direct_2d_lap(
                        sx,
                        sy,
                        tx,
                        ty,
                        qd,
                        dxd,
                        dyd,
                        float(sc.real),
                        w_chg,
                        w_dip,
                        pot[d],
                        gxd,
                        gyd,
                    )
            else:
                pot_r = np.zeros((nd, n_tgt), dtype=np.float64)
                pot_i = np.zeros((nd, n_tgt), dtype=np.float64)
                grad_r = (
                    np.zeros((nd, 2, n_tgt), dtype=np.float64)
                    if pg == 2
                    else None
                )
                grad_i = (
                    np.zeros((nd, 2, n_tgt), dtype=np.float64)
                    if pg == 2
                    else None
                )
                k_c_arg = k_c if is_cplx else complex(kap_f, 0.0)
                sc_r = float(sc.real)
                sc_i = float(sc.imag) if is_cplx else 0.0
                for d in range(nd):
                    qr_d = (
                        np.ascontiguousarray(np.real(q_in[d]), dtype=np.float64)
                        if q_in is not None
                        else dummy_f
                    )
                    qi_d = (
                        np.ascontiguousarray(np.imag(q_in[d]), dtype=np.float64)
                        if (q_in is not None and is_cplx)
                        else dummy_f
                    )
                    dxr_d = (
                        np.ascontiguousarray(np.real(d_in[d, 0]), dtype=np.float64)
                        if d_in is not None
                        else dummy_f
                    )
                    dxi_d = (
                        np.ascontiguousarray(np.imag(d_in[d, 0]), dtype=np.float64)
                        if (d_in is not None and is_cplx)
                        else dummy_f
                    )
                    dyr_d = (
                        np.ascontiguousarray(np.real(d_in[d, 1]), dtype=np.float64)
                        if d_in is not None
                        else dummy_f
                    )
                    dyi_d = (
                        np.ascontiguousarray(np.imag(d_in[d, 1]), dtype=np.float64)
                        if (d_in is not None and is_cplx)
                        else dummy_f
                    )
                    lib.af_bessel2d_direct_p2p(
                        1 if is_cplx else 0,
                        has_chg,
                        has_dip,
                        pg,
                        float(k_c_arg.real),
                        float(k_c_arg.imag),
                        sc_r,
                        sc_i,
                        n_src,
                        n_tgt,
                        sx,
                        sy,
                        tx,
                        ty,
                        qr_d,
                        qi_d,
                        dxr_d,
                        dxi_d,
                        dyr_d,
                        dyi_d,
                        pot_r[d],
                        pot_i[d],
                        grad_r[d, 0] if grad_r is not None else dummy_f,
                        grad_i[d, 0] if grad_i is not None else dummy_f,
                        grad_r[d, 1] if grad_r is not None else dummy_f,
                        grad_i[d, 1] if grad_i is not None else dummy_f,
                    )
                if is_cplx:
                    pot = pot_r + 1j * pot_i
                    grad = (
                        None
                        if pg == 1
                        else (grad_r + 1j * grad_i)  # type: ignore[operator]
                    )
                else:
                    pot = pot_r
                    grad = grad_r
        else:
            sx = np.ascontiguousarray(src[0], dtype=np.float64)
            sy = np.ascontiguousarray(src[1], dtype=np.float64)
            sz = np.ascontiguousarray(src[2], dtype=np.float64)
            tx = np.ascontiguousarray(tgt[0], dtype=np.float64)
            ty = np.ascontiguousarray(tgt[1], dtype=np.float64)
            tz = np.ascontiguousarray(tgt[2], dtype=np.float64)
            pot = np.zeros((nd, n_tgt), dtype=np.float64)
            grad = (
                np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 2 else None
            )
            direct_fn = (
                lib.adaptive_direct_3d_yuk
                if kernel == "yukawa"
                else lib.adaptive_direct_3d_lap
            )
            for d in range(nd):
                qd = q_in[d] if q_in is not None else z_src
                dxd = d_in[d, 0] if d_in is not None else z_src
                dyd = d_in[d, 1] if d_in is not None else z_src
                dzd = d_in[d, 2] if d_in is not None else z_src
                gxd = (
                    grad[d, 0]
                    if (pg == 2 and grad is not None)
                    else np.zeros(n_tgt, dtype=np.float64)
                )
                gyd = (
                    grad[d, 1]
                    if (pg == 2 and grad is not None)
                    else np.zeros(n_tgt, dtype=np.float64)
                )
                gzd = (
                    grad[d, 2]
                    if (pg == 2 and grad is not None)
                    else np.zeros(n_tgt, dtype=np.float64)
                )
                direct_kwargs: dict[str, Any] = {
                    "sx": sx,
                    "sy": sy,
                    "sz": sz,
                    "tx": tx,
                    "ty": ty,
                    "tz": tz,
                    "q": qd,
                    "dx_d": dxd,
                    "dy_d": dyd,
                    "dz_d": dzd,
                    "scale": float(sc.real),
                    "w_chg": w_chg,
                    "w_dip": w_dip,
                    "pot": pot[d],
                    "gx": gxd,
                    "gy": gyd,
                    "gz": gzd,
                }
                if kernel == "yukawa":
                    direct_kwargs["kappa"] = kap_f
                direct_fn(**direct_kwargs)

    if pot.dtype != out_dt:
        pot = np.ascontiguousarray(pot, dtype=out_dt)
    if grad is not None and grad.dtype != out_dt:
        grad = np.ascontiguousarray(grad, dtype=out_dt)
    if squeezed:
        pot = pot[0]
        if grad is not None:
            grad = grad[0]
    return pot, grad
