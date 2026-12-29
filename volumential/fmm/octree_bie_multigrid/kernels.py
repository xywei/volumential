# SPDX-License-Identifier: MIT
"""Multigrid PDE kernel evaluators, BSR builders, and batched List-2 blocks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import sparse as sps

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
    native_c_omg_bie_kernel as _get_mg_loopty_kernel,
    set_omg_omp_threads as _set_mg_omp_threads,
)
from volumential.fmm.octree_bie_multigrid.types import (
    MultigridKernelSpec,
    _mg_arr_f64,
    _mg_arr_i64,
)
from volumential.kernels.greens import (
    eval_scalar_dl_grad_y,
    eval_scalar_sl_greens,
    eval_vector_dl_greens_3d,
    eval_vector_dl_tensor_3d,
    eval_vector_sl_greens_3d,
)


def _aniso_inv_and_pref(spec: MultigridKernelSpec) -> tuple[np.ndarray, float]:
    """Return ``(A_inv, 1 / (4*pi*sqrt(det A)))`` for anisotropic diffusion."""
    pde = spec.resolved_aniso_pde
    assert pde.metric_inv is not None
    a_inv = np.asarray(pde.metric_inv, dtype=np.float64)
    det_a_inv = float(np.linalg.det(a_inv))
    inv_pref = math.sqrt(det_a_inv) / (4.0 * math.pi)
    return a_inv, inv_pref


def eval_multigrid_sl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate single-layer kernel :math:`G(\\mathbf{x} - \\mathbf{y})`.

    Parameters
    ----------
    x_tgt:
        Target coordinates of shape ``(..., nt, d)``.
    y_src:
        Source coordinates of shape ``(..., ns, d)``.
    spec:
        :class:`MultigridKernelSpec`.

    Returns
    -------
    np.ndarray
        Kernel array of shape ``(..., nt, ns)`` with zero on exact diagonals.
    """
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    a_inv, inv_pref = (
        _aniso_inv_and_pref(spec)
        if spec.family == "anisotropic_diffusion"
        else (None, None)
    )
    return eval_scalar_sl_greens(
        diff,
        dim=spec.dim,
        family=spec.family,
        param=spec.param,
        aniso_metric_inv=a_inv,
        aniso_prefactor=inv_pref,
    )


def eval_multigrid_dl_grad_y(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate dipole gradient :math:`\\nabla_y G` (or conormal gradient).

    Dotting the returned array along its last axis with outward source unit
    normals :math:`\\mathbf{n}(\\mathbf{y})` yields the exact double-layer
    kernel :math:`\\partial_{\\nu_y} G(\\mathbf{x} - \\mathbf{y})`.

    Parameters
    ----------
    x_tgt:
        Target coordinates of shape ``(..., nt, d)``.
    y_src:
        Source coordinates of shape ``(..., ns, d)``.
    spec:
        :class:`MultigridKernelSpec`.

    Returns
    -------
    np.ndarray
        Gradient array of shape ``(..., nt, ns, d)``.
    """
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    a_inv, inv_pref = (
        _aniso_inv_and_pref(spec)
        if spec.family == "anisotropic_diffusion"
        else (None, None)
    )
    return eval_scalar_dl_grad_y(
        diff,
        dim=spec.dim,
        family=spec.family,
        param=spec.param,
        aniso_metric_inv=a_inv,
        aniso_prefactor=inv_pref,
    )


def eval_multigrid_dl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    n_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate the double-layer kernel ``dG(x - y) / d(nu_y)``."""
    grad_y = eval_multigrid_dl_grad_y(x_tgt, y_src, spec)
    return np.sum(grad_y * n_src[..., None, :, :], axis=-1)


def eval_multigrid_vec_sl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate 3D vector single-layer tensor kernel (Stokeslet or Kelvinlet).

    Parameters
    ----------
    x_tgt:
        Target coordinates of shape ``(..., nt, 3)``.
    y_src:
        Source coordinates of shape ``(..., ns, 3)``.
    spec:
        :class:`MultigridKernelSpec` with ``family`` in
        ``{"stokes", "navier_elasticity"}``.

    Returns
    -------
    np.ndarray
        Tensor array of shape ``(..., nt, ns, 3, 3)`` with zero on exact
        diagonals.
    """
    if not spec.is_vector:
        raise ValueError(
            "eval_multigrid_vec_sl_kernel requires a vector kernel, "
            f"got {spec.family!r}"
        )
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    mu = float(spec.viscosity if spec.family == "stokes" else spec.shear_modulus)
    return eval_vector_sl_greens_3d(
        diff, family=spec.family, mu=mu, nu=float(spec.poisson_ratio)
    )


def eval_multigrid_vec_dl_tensor(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate dipole-separated 3D vector DL tensor :math:`\\mathcal{D}_{ija}`.

    Contracting the last axis ``a`` with outward unit source normals
    :math:`\\mathbf{n}(\\mathbf{y})` yields the exact 3D Stokes Stresslet or
    3D Navier linear-elasticity traction double-layer kernel
    :math:`T_{ij}(\\mathbf{x}, \\mathbf{y})`.

    Returns
    -------
    np.ndarray
        Coordinate-only tensor of shape ``(..., nt, ns, 3, 3, 3)`` indexed as
        ``(..., t, s, i, j, a)``.
    """
    if not spec.is_vector:
        raise ValueError(
            "eval_multigrid_vec_dl_tensor requires a vector kernel, "
            f"got {spec.family!r}"
        )
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    return eval_vector_dl_tensor_3d(
        diff, family=spec.family, nu=float(spec.poisson_ratio)
    )


def eval_multigrid_vec_dl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    n_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate 3D vector double-layer kernel (Stokes Stresslet / Navier Traction).

    Returns
    -------
    np.ndarray
        Tensor array of shape ``(..., nt, ns, 3, 3)`` with zero on exact
        diagonals.
    """
    if not spec.is_vector:
        raise ValueError(
            "eval_multigrid_vec_dl_kernel requires a vector kernel, "
            f"got {spec.family!r}"
        )
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    return eval_vector_dl_greens_3d(
        diff,
        n_src[..., None, :, :],
        family=spec.family,
        nu=float(spec.poisson_ratio),
    )


def _build_reverse_pair_map(
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
) -> np.ndarray:
    """Return ``rev[k] = index of (src[k], tgt[k])`` or ``-1`` if absent."""
    n_p = int(tgt_idx.size)
    if n_p == 0:
        return np.zeros(0, dtype=np.int64)
    t_arr = np.asarray(tgt_idx, dtype=np.int64)
    s_arr = np.asarray(src_idx, dtype=np.int64)
    stride = int(max(int(np.max(t_arr)), int(np.max(s_arr)))) + 1
    keys = t_arr * stride + s_arr
    order = np.argsort(keys)
    sorted_keys = keys[order]
    rev_keys = s_arr * stride + t_arr
    pos = np.searchsorted(sorted_keys, rev_keys)
    valid = (pos < n_p) & (sorted_keys[np.minimum(pos, n_p - 1)] == rev_keys)
    rev = np.full(n_p, -1, dtype=np.int64)
    rev[valid] = order[pos[valid]]
    return rev


def _symmetrize_box_pair_blocks(
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    blocks: np.ndarray,
    *,
    in_place: bool = False,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Enforce exact block symmetry ``B(t, s) = 0.5 * (B(t, s) + B(s, t)^T)``."""
    n_p = int(tgt_idx.size)
    if n_p == 0:
        return blocks if in_place else blocks.copy()
    rev = _build_reverse_pair_map(tgt_idx, src_idx)
    if (
        use_compiled_c
        and not np.iscomplexobj(blocks)
        and blocks.dtype == np.float64
        and blocks.ndim == 3
        and blocks.shape[1] == blocks.shape[2]
        and bool(np.all(rev >= 0))
    ):
        inp_c = np.ascontiguousarray(blocks, dtype=np.float64)
        out_c = np.empty_like(inp_c)
        _set_mg_omp_threads(int(n_threads))
        k_sym = _get_mg_loopty_kernel(
            "symmetrize_box_pairs",
            "<f8",
            parallel=(int(n_threads) != 1 and n_p >= 64),
        )
        k_sym(
            rev_idx=np.ascontiguousarray(rev, dtype=np.int64),
            blocks_in=inp_c,
            blocks_out=out_c,
        )
        if in_place:
            blocks[...] = out_c
            return blocks
        return out_c
    out = blocks.copy()
    has_rev = rev >= 0
    if np.any(has_rev):
        idx_v = np.nonzero(has_rev)[0]
        rev_v = rev[idx_v]
        out[idx_v] = 0.5 * (
            blocks[idx_v] + np.swapaxes(blocks[rev_v], -1, -2)
        )
    return out


def _build_bsr_from_box_pairs(
    blocks: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    n_row_boxes: int,
    n_col_boxes: int,
    r_row: int,
    r_col: int,
) -> sps.bsr_matrix:
    """Pack block list ``(P, r_row, r_col)`` into a compiled SciPy BSR matrix."""
    n_rows = n_row_boxes * r_row
    n_cols = n_col_boxes * r_col
    n_pairs = int(tgt_idx.size)
    if n_pairs == 0:
        return sps.bsr_matrix(
            (
                np.zeros((0, r_row, r_col), dtype=blocks.dtype),
                np.zeros(0, dtype=np.int32),
                np.zeros(n_row_boxes + 1, dtype=np.int32),
            ),
            shape=(n_rows, n_cols),
        )
    is_sorted = n_pairs <= 1 or bool(
        np.all(
            (tgt_idx[:-1] < tgt_idx[1:])
            | ((tgt_idx[:-1] == tgt_idx[1:]) & (src_idx[:-1] <= src_idx[1:]))
        )
    )
    if is_sorted and blocks.flags["C_CONTIGUOUS"]:
        t_sorted = tgt_idx
        s_sorted = np.ascontiguousarray(src_idx, dtype=np.int32)
        b_sorted = blocks
    else:
        order = np.lexsort((src_idx, tgt_idx))
        t_sorted = tgt_idx[order]
        s_sorted = np.ascontiguousarray(src_idx[order], dtype=np.int32)
        b_sorted = np.ascontiguousarray(blocks[order])
    counts = np.bincount(t_sorted, minlength=n_row_boxes)
    indptr = np.zeros(n_row_boxes + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    return sps.bsr_matrix((b_sorted, s_sorted, indptr), shape=(n_rows, n_cols))


def _eval_list2_skel_kernels(
    skel_coords: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    n_boxes: int,
    spec: MultigridKernelSpec,
    *,
    need_sl: bool,
    need_dl: bool,
    dt: np.dtype[Any],
    chunk_size: int = 1024,
) -> tuple[sps.bsr_matrix | None, tuple[sps.bsr_matrix, ...] | None]:
    """Build sparse BSR skeleton-space List-2 kernel matrices ``G_skel``."""
    n_pairs = int(tgt_idx.size)
    s_pad = int(skel_coords.shape[1])
    dim = spec.dim
    sl_bsr: sps.bsr_matrix | None = None
    dl_bsr: tuple[sps.bsr_matrix, ...] | None = None
    if need_sl:
        sl_blks = np.zeros((n_pairs, s_pad, s_pad), dtype=dt)
        for c0 in range(0, n_pairs, chunk_size):
            c1 = min(n_pairs, c0 + chunk_size)
            xt = skel_coords[tgt_idx[c0:c1]]
            ys = skel_coords[src_idx[c0:c1]]
            sl_blks[c0:c1] = eval_multigrid_sl_kernel(xt, ys, spec)
        sl_bsr = _build_bsr_from_box_pairs(
            sl_blks, tgt_idx, src_idx, n_boxes, n_boxes, s_pad, s_pad
        )
    if need_dl:
        dl_blks = [
            np.zeros((n_pairs, s_pad, s_pad), dtype=dt) for _ in range(dim)
        ]
        for c0 in range(0, n_pairs, chunk_size):
            c1 = min(n_pairs, c0 + chunk_size)
            xt = skel_coords[tgt_idx[c0:c1]]
            ys = skel_coords[src_idx[c0:c1]]
            grad_y = eval_multigrid_dl_grad_y(xt, ys, spec)
            for a in range(dim):
                dl_blks[a][c0:c1] = grad_y[..., a]
        dl_bsr = tuple(
            _build_bsr_from_box_pairs(
                dl_blks[a], tgt_idx, src_idx, n_boxes, n_boxes, s_pad, s_pad
            )
            for a in range(dim)
        )
    return sl_bsr, dl_bsr


def _eval_list2_blocks_batched(
    skel_coords: np.ndarray,
    monopole_tgt_m: np.ndarray,
    monopole_src_m: np.ndarray,
    dipole_m: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    spec: MultigridKernelSpec,
    beta: complex,
    gamma: complex,
    dt: np.dtype[Any],
    *,
    chunk_size: int = 1024,
    hypersingular_curl_m: np.ndarray | None = None,
    rank1_vec_levels: np.ndarray | None = None,
    rank1_alpha: float = 0.0,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Evaluate List-2 blocks ``(P, r_pad, r_pad)`` in C99+OpenMP or chunks."""
    n_pairs = int(tgt_idx.size)
    r_pad = int(monopole_tgt_m.shape[1])
    out = np.zeros((n_pairs, r_pad, r_pad), dtype=dt)
    use_hyper = hypersingular_curl_m is not None
    use_r1 = rank1_vec_levels is not None and abs(rank1_alpha) > 0.0
    if n_pairs == 0 or (
        abs(beta) == 0.0 and abs(gamma) == 0.0 and not use_hyper and not use_r1
    ):
        return out

    use_dl = abs(beta) > 0.0
    use_sl = abs(gamma) > 0.0
    c_fam_map = {"laplace": 0, "yukawa": 1, "anisotropic_diffusion": 3}
    c_ok = (
        use_compiled_c
        and (not np.issubdtype(dt, np.complexfloating))
        and spec.family in c_fam_map
        and (spec.dim == 3 or (spec.dim == 2 and spec.family == "laplace"))
    )
    lib_c = _get_mg_compiled_lib() if c_ok else None
    if lib_c is not None:
        s_pad = int(skel_coords.shape[1])
        sc_c = np.ascontiguousarray(skel_coords, dtype=np.float64)
        mt_c = np.ascontiguousarray(monopole_tgt_m, dtype=np.float64)
        ms_c = np.ascontiguousarray(monopole_src_m, dtype=np.float64)
        dp_c = (
            np.ascontiguousarray(dipole_m, dtype=np.float64)
            if use_dl
            else None
        )
        cm_c = (
            np.ascontiguousarray(hypersingular_curl_m, dtype=np.float64)
            if use_hyper and hypersingular_curl_m is not None
            else None
        )
        r1_c = (
            np.ascontiguousarray(rank1_vec_levels, dtype=np.float64)
            if use_r1 and rank1_vec_levels is not None
            else None
        )
        r1_nc = (
            int(rank1_vec_levels.shape[1])
            if (r1_c is not None and rank1_vec_levels is not None)
            else 0
        )
        a_inv_c: np.ndarray | None = None
        aniso_pref = 0.0
        if spec.family == "anisotropic_diffusion":
            a_inv_mat, aniso_pref = _aniso_inv_and_pref(spec)
            a_inv_c = np.ascontiguousarray(a_inv_mat.ravel(), dtype=np.float64)
        ti_c = np.ascontiguousarray(tgt_idx, dtype=np.int64)
        si_c = np.ascontiguousarray(src_idx, dtype=np.int64)
        # Exploit exact (bt, bs) <-> (bs, bt) transpose symmetry when symmetric
        can_sym = (not use_dl) and (
            (not use_sl) or bool(np.array_equal(mt_c, ms_c))
        )
        rev_c = _build_reverse_pair_map(ti_c, si_c) if can_sym else None
        lib_c.mg_eval_list2_scalar_f64(
            int(spec.dim),
            int(c_fam_map[spec.family]),
            float(spec.param),
            _mg_arr_f64(a_inv_c),
            float(aniso_pref),
            float(beta.real),
            float(gamma.real),
            1 if use_hyper else 0,
            int(r1_nc),
            float(rank1_alpha),
            int(n_pairs),
            int(r_pad),
            int(s_pad),
            _mg_arr_i64(ti_c),
            _mg_arr_i64(si_c),
            1 if rev_c is not None else 0,
            _mg_arr_i64(rev_c),
            _mg_arr_f64(sc_c),
            _mg_arr_f64(mt_c),
            _mg_arr_f64(ms_c),
            _mg_arr_f64(dp_c),
            _mg_arr_f64(cm_c),
            _mg_arr_f64(r1_c),
            _mg_arr_f64(out),
            int(n_threads),
        )
        return out

    b_val: Any = beta if np.issubdtype(dt, np.complexfloating) else float(beta.real)
    g_val: Any = (
        gamma if np.issubdtype(dt, np.complexfloating) else float(gamma.real)
    )
    dim = spec.dim

    for c0 in range(0, n_pairs, chunk_size):
        c1 = min(n_pairs, c0 + chunk_size)
        ti = tgt_idx[c0:c1]
        si = src_idx[c0:c1]
        xt = skel_coords[ti]  # (C, s_pad, d)
        ys = skel_coords[si]  # (C, s_pad, d)
        mt = monopole_tgt_m[ti]  # (C, r_pad, s_pad)

        acc = np.zeros((c1 - c0, r_pad, r_pad), dtype=dt)
        if use_sl or use_hyper:
            k_sl = eval_multigrid_sl_kernel(xt, ys, spec)  # (C, s_pad, s_pad)
            if use_sl:
                ms = monopole_src_m[si]  # (C, r_pad, s_pad)
                tmp = np.matmul(mt, k_sl)
                acc += g_val * np.matmul(tmp, np.swapaxes(ms, -1, -2))
            if use_hyper:
                assert hypersingular_curl_m is not None
                cm_t = hypersingular_curl_m[ti]  # (C, d, r_pad, s_pad)
                cm_s = hypersingular_curl_m[si]  # (C, d, r_pad, s_pad)
                for a in range(dim):
                    tmp = np.matmul(cm_t[:, a, :, :], k_sl)
                    acc += np.matmul(tmp, np.swapaxes(cm_s[:, a, :, :], -1, -2))
        if use_dl:
            grad_y = eval_multigrid_dl_grad_y(xt, ys, spec)  # (C, s_pad, s_pad, d)
            dm_s = dipole_m[si]  # (C, d, r_pad, s_pad)
            for a in range(dim):
                tmp = np.matmul(mt, grad_y[..., a])
                acc += b_val * np.matmul(tmp, np.swapaxes(dm_s[:, a, :, :], -1, -2))
        if use_r1:
            assert rank1_vec_levels is not None
            vt = rank1_vec_levels[ti]  # (C, n_comp, r_pad)
            vs = rank1_vec_levels[si]  # (C, n_comp, r_pad)
            acc += rank1_alpha * np.einsum("bki,bkj->bij", vt, vs, optimize=True)
        out[c0:c1] = acc
    return out


def _eval_vec_list2_skel_kernels(
    skel_coords: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    n_boxes: int,
    spec: MultigridKernelSpec,
    *,
    chunk_size: int = 512,
) -> tuple[tuple[sps.bsr_matrix, ...], ...]:
    """Build 3x3 grid of sparse BSR skeleton-space List-2 SL vector kernels."""
    n_pairs = int(tgt_idx.size)
    s_pad = int(skel_coords.shape[1])
    sl_blks = [
        [np.zeros((n_pairs, s_pad, s_pad), dtype=np.float64) for _ in range(3)]
        for _ in range(3)
    ]
    for c0 in range(0, n_pairs, chunk_size):
        c1 = min(n_pairs, c0 + chunk_size)
        xt = skel_coords[tgt_idx[c0:c1]]
        ys = skel_coords[src_idx[c0:c1]]
        k_vec = eval_multigrid_vec_sl_kernel(xt, ys, spec)  # (C, s, s, 3, 3)
        for ci in range(3):
            for cj in range(3):
                sl_blks[ci][cj][c0:c1] = k_vec[..., ci, cj]
    return tuple(
        tuple(
            _build_bsr_from_box_pairs(
                sl_blks[ci][cj],
                tgt_idx,
                src_idx,
                n_boxes,
                n_boxes,
                s_pad,
                s_pad,
            )
            for cj in range(3)
        )
        for ci in range(3)
    )


def _eval_vec_list2_blocks_batched(
    skel_coords: np.ndarray,
    mono_sc_tgt: np.ndarray,
    mono_sc_src: np.ndarray,
    dip_sc: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    spec: MultigridKernelSpec,
    beta: float,
    gamma: float,
    *,
    vec_mono_tgt: np.ndarray | None = None,
    vec_mono_src: np.ndarray | None = None,
    rank1_vec_levels: np.ndarray | None = None,
    rank1_alpha: float = 0.0,
    chunk_size: int = 512,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Evaluate 3D vector List-2 blocks ``(P, r_vec, r_vec)`` in C99 or chunks.

    Supports both component-replicated bases ``Q_scalar kron I_3`` (fast path
    using scalar moments) and coupled ``energy_orthonormal`` bases (using
    per-component vector moments ``vec_mono_tgt`` / ``vec_mono_src``).
    """
    n_pairs = int(tgt_idx.size)
    use_vec_m = vec_mono_tgt is not None and vec_mono_src is not None
    r_sc = int(mono_sc_tgt.shape[1])
    if use_vec_m:
        assert vec_mono_tgt is not None
        r_vec = int(vec_mono_tgt.shape[2])
    else:
        r_vec = 3 * r_sc
    out = np.zeros((n_pairs, r_vec, r_vec), dtype=np.float64)
    use_r1 = rank1_vec_levels is not None and abs(rank1_alpha) > 0.0
    if n_pairs == 0 or (abs(beta) == 0.0 and abs(gamma) == 0.0 and not use_r1):
        return out

    use_sl = abs(gamma) > 0.0
    use_dl = abs(beta) > 0.0
    lib_c = _get_mg_compiled_lib() if use_compiled_c else None
    if lib_c is not None:
        s_pad = int(skel_coords.shape[1])
        vec_fam = 0 if spec.family == "stokes" else 1
        mu_v = (
            float(spec.viscosity)
            if spec.family == "stokes"
            else float(spec.shear_modulus)
        )
        nu_v = float(spec.poisson_ratio)
        sc_c = np.ascontiguousarray(skel_coords, dtype=np.float64)
        mt_c = np.ascontiguousarray(mono_sc_tgt, dtype=np.float64)
        ms_c = np.ascontiguousarray(mono_sc_src, dtype=np.float64)
        dp_c = np.ascontiguousarray(dip_sc, dtype=np.float64) if use_dl else None
        vmt_c = (
            np.ascontiguousarray(vec_mono_tgt, dtype=np.float64)
            if use_vec_m and vec_mono_tgt is not None
            else None
        )
        vms_c = (
            np.ascontiguousarray(vec_mono_src, dtype=np.float64)
            if use_vec_m and vec_mono_src is not None
            else None
        )
        r1_c = (
            np.ascontiguousarray(rank1_vec_levels, dtype=np.float64)
            if use_r1 and rank1_vec_levels is not None
            else None
        )
        r1_nc = (
            int(rank1_vec_levels.shape[1])
            if (r1_c is not None and rank1_vec_levels is not None)
            else 0
        )
        ti_c = np.ascontiguousarray(tgt_idx, dtype=np.int64)
        si_c = np.ascontiguousarray(src_idx, dtype=np.int64)
        lib_c.mg_eval_list2_vec_f64(
            int(vec_fam),
            float(mu_v),
            float(nu_v),
            float(beta),
            float(gamma),
            1 if use_vec_m else 0,
            int(r1_nc),
            float(rank1_alpha),
            int(n_pairs),
            int(r_vec),
            int(r_sc),
            int(s_pad),
            _mg_arr_i64(ti_c),
            _mg_arr_i64(si_c),
            _mg_arr_f64(sc_c),
            _mg_arr_f64(mt_c),
            _mg_arr_f64(ms_c),
            _mg_arr_f64(dp_c),
            _mg_arr_f64(vmt_c),
            _mg_arr_f64(vms_c),
            _mg_arr_f64(r1_c),
            _mg_arr_f64(out),
            int(n_threads),
        )
        return out

    for c0 in range(0, n_pairs, chunk_size):
        c1 = min(n_pairs, c0 + chunk_size)
        ti = tgt_idx[c0:c1]
        si = src_idx[c0:c1]
        xt = skel_coords[ti]
        ys = skel_coords[si]
        c_len = c1 - c0
        acc = np.zeros((c_len, r_vec, r_vec), dtype=np.float64)

        if use_sl:
            k_sl = eval_multigrid_vec_sl_kernel(xt, ys, spec)  # (C, s, s, 3, 3)
            if use_vec_m:
                assert vec_mono_tgt is not None and vec_mono_src is not None
                vmt = vec_mono_tgt[ti]  # (C, 3, r_vec, s)
                vms = vec_mono_src[si]  # (C, 3, r_vec, s)
                for ci in range(3):
                    for cj in range(3):
                        tmp = np.matmul(vmt[:, ci, :, :], k_sl[..., ci, cj])
                        acc += gamma * np.matmul(
                            tmp, np.swapaxes(vms[:, cj, :, :], -1, -2)
                        )
            else:
                mt = mono_sc_tgt[ti]  # (C, r_sc, s)
                ms = mono_sc_src[si]  # (C, r_sc, s)
                ms_t = np.swapaxes(ms, -1, -2)
                for ci in range(3):
                    for cj in range(3):
                        blk_ij = gamma * np.matmul(
                            np.matmul(mt, k_sl[..., ci, cj]), ms_t
                        )
                        acc[:, ci::3, cj::3] += blk_ij

        if use_dl:
            d_ten = eval_multigrid_vec_dl_tensor(
                xt, ys, spec
            )  # (C, s, s, 3, 3, 3)
            mt = mono_sc_tgt[ti]  # (C, r_sc, s)
            ds = dip_sc[si]  # (C, 3, r_sc, s)
            for ci in range(3):
                for cj in range(3):
                    blk_ij = np.zeros(
                        (c_len, mt.shape[1], mt.shape[1]), dtype=np.float64
                    )
                    for a in range(3):
                        tmp = np.matmul(mt, d_ten[..., ci, cj, a])
                        blk_ij += np.matmul(
                            tmp, np.swapaxes(ds[:, a, :, :], -1, -2)
                        )
                    acc[:, ci::3, cj::3] += beta * blk_ij

        if use_r1:
            assert rank1_vec_levels is not None
            vt = rank1_vec_levels[ti]
            vs = rank1_vec_levels[si]
            acc += rank1_alpha * np.einsum("bki,bkj->bij", vt, vs, optimize=True)

        out[c0:c1] = acc
    return out
