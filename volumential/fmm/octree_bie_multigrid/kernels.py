# SPDX-License-Identifier: MIT
"""Multigrid 2D/3D real & complex PDE kernel evaluators and BSR List-2 builders."""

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
    _mg_arr_val,
)
from volumential.kernels.greens import (
    eval_scalar_dl_grad_y,
    eval_scalar_sl_greens,
    eval_vector_dl_greens_3d,
    eval_vector_dl_tensor_3d,
    eval_vector_sl_greens_3d,
)


_SCALAR_FAMILY_CODES: dict[str, int] = {
    "laplace": 0, "yukawa": 1, "helmholtz": 2, "anisotropic_diffusion": 3,
}


def _aniso_inv_and_pref(spec: MultigridKernelSpec) -> tuple[np.ndarray, float]:
    """Return ``(A_inv, sqrt(det(A_inv)) / (2*pi or 4*pi))`` for 2D/3D aniso."""
    pde = spec.resolved_aniso_pde
    assert pde.metric_inv is not None
    a_inv = np.asarray(pde.metric_inv, dtype=np.float64)
    return a_inv, math.sqrt(float(np.linalg.det(a_inv))) / (
        2.0 * math.pi if spec.dim == 2 else 4.0 * math.pi
    )


def eval_multigrid_sl_kernel(
    x_tgt: np.ndarray, y_src: np.ndarray, spec: MultigridKernelSpec
) -> np.ndarray:
    """Evaluate 2D/3D single-layer kernel :math:`G(\\mathbf{x} - \\mathbf{y})`."""
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    a_inv, pref = (
        _aniso_inv_and_pref(spec)
        if spec.family == "anisotropic_diffusion"
        else (None, None)
    )
    if a_inv is not None and pref is not None and spec.dim == 2:
        quad = np.einsum("...i,ij,...j->...", diff, a_inv, diff)
        nz = quad > 1e-28
        return np.where(nz, -0.5 * pref * np.log(np.where(nz, quad, 1.0)), 0.0)
    return eval_scalar_sl_greens(
        diff, dim=spec.dim, family=spec.family, param=spec.param,
        aniso_metric_inv=a_inv, aniso_prefactor=pref,
    )


def eval_multigrid_dl_grad_y(
    x_tgt: np.ndarray, y_src: np.ndarray, spec: MultigridKernelSpec
) -> np.ndarray:
    """Evaluate 2D/3D dipole/conormal gradient :math:`\\nabla_y G`."""
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    a_inv, pref = (
        _aniso_inv_and_pref(spec)
        if spec.family == "anisotropic_diffusion"
        else (None, None)
    )
    if a_inv is not None and pref is not None and spec.dim == 2:
        quad = np.einsum("...i,ij,...j->...", diff, a_inv, diff)
        nz = quad > 1e-28
        return diff * np.where(nz, pref / np.where(nz, quad, 1.0), 0.0)[..., None]
    return eval_scalar_dl_grad_y(
        diff, dim=spec.dim, family=spec.family, param=spec.param,
        aniso_metric_inv=a_inv, aniso_prefactor=pref,
    )


def eval_multigrid_dl_kernel(
    x_tgt: np.ndarray, y_src: np.ndarray, n_src: np.ndarray,
    spec: MultigridKernelSpec
) -> np.ndarray:
    """Evaluate the double-layer kernel ``dG(x - y) / d(nu_y)``."""
    return np.sum(eval_multigrid_dl_grad_y(x_tgt, y_src, spec) * n_src[..., None, :,
        :], axis=-1)


def _r2_inv_2d(diff: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(d, ir2, mlog_r)`` safely masked at ``r^2 <= 1e-28``."""
    d = np.asarray(diff, dtype=np.float64)
    r2 = np.sum(d * d, axis=-1)
    nz = r2 > 1e-28
    sr2 = np.where(nz, r2, 1.0)
    return d, np.where(nz, 1.0 / sr2, 0.0), np.where(nz, -0.5 * np.log(sr2), 0.0)


def eval_multigrid_vec_sl_kernel(
    x_tgt: np.ndarray, y_src: np.ndarray, spec: MultigridKernelSpec
) -> np.ndarray:
    """Evaluate 2D/3D vector single-layer kernel (Stokeslet or Kelvinlet)."""
    if not spec.is_vector:
        raise ValueError(
            "eval_multigrid_vec_sl_kernel requires vector kernel, "
            f"got {spec.family!r}"
        )
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    mu = float(spec.viscosity if spec.family == "stokes" else spec.shear_modulus)
    nu = float(spec.poisson_ratio)
    if spec.dim == 2:
        d, ir2, mlog_r = _r2_inv_2d(diff)
        rr = d[..., :, None] * d[..., None, :]
        pref = (
            1.0 / (4.0 * math.pi * mu)
            if spec.family == "stokes"
            else 1.0 / (8.0 * math.pi * mu * (1.0 - nu))
        )
        kap = 1.0 if spec.family == "stokes" else (3.0 - 4.0 * nu)
        return pref * ((kap * mlog_r)[..., None, None] * np.eye(2) + rr * ir2[...,
            None, None])
    return eval_vector_sl_greens_3d(diff, family=spec.family, mu=mu, nu=nu)


def eval_multigrid_vec_dl_tensor(
    x_tgt: np.ndarray, y_src: np.ndarray, spec: MultigridKernelSpec
) -> np.ndarray:
    """Evaluate dipole-separated 2D/3D vector DL tensor :math:`\\mathcal{D}`."""
    if not spec.is_vector:
        raise ValueError(
            "eval_multigrid_vec_dl_tensor requires vector kernel, "
            f"got {spec.family!r}"
        )
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    nu = float(spec.poisson_ratio)
    if spec.dim == 2:
        d, ir2, _ = _r2_inv_2d(diff)
        ir4 = ir2 * ir2
        r_ija = d[..., :, None, None] * d[..., None, :, None] * d[..., None, None, :]
        if spec.family == "stokes":
            return (1.0 / math.pi) * r_ija * ir4[..., None, None, None]
        eye2 = np.eye(2, dtype=np.float64)
        sym_t = (
            eye2[:, :, None] * d[..., None, None, :]
            + eye2[:, None, :] * d[..., None, :, None]
            - eye2[None, :, :] * d[..., :, None, None]
        )
        return (1.0 / (4.0 * math.pi * (1.0 - nu))) * (
            2.0 * r_ija * ir4[..., None, None, None]
            + (1.0 - 2.0 * nu) * sym_t * ir2[..., None, None, None]
        )
    return eval_vector_dl_tensor_3d(diff, family=spec.family, nu=nu)


def eval_multigrid_vec_dl_kernel(
    x_tgt: np.ndarray, y_src: np.ndarray, n_src: np.ndarray,
    spec: MultigridKernelSpec
) -> np.ndarray:
    """Evaluate 2D/3D vector double-layer kernel (Stresslet / Navier Traction)."""
    if not spec.is_vector:
        raise ValueError(
            "eval_multigrid_vec_dl_kernel requires vector kernel, "
            f"got {spec.family!r}"
        )
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    nu = float(spec.poisson_ratio)
    if spec.dim == 2:
        n_b = n_src[..., None, :, :]
        d, ir2, _ = _r2_inv_2d(diff)
        ir4, rdn = ir2 * ir2, np.sum(d * n_b, axis=-1)
        rr = d[..., :, None] * d[..., None, :]
        if spec.family == "stokes":
            return rr * ((1.0 / math.pi) * rdn * ir4)[..., None, None]
        om2 = 1.0 - 2.0 * nu
        nr_asym = n_b[..., :, None] * d[..., None, :] - d[..., :, None] * n_b[...,
            None, :]
        return (1.0 / (4.0 * math.pi * (1.0 - nu))) * (
            (om2 * rdn * ir2)[..., None, None] * np.eye(2)
            + (2.0 * rdn * ir4)[..., None, None] * rr
            + (om2 * ir2)[..., None, None] * nr_asym
        )
    return eval_vector_dl_greens_3d(diff, n_src[..., None, :, :], family=spec.family,
        nu=nu)


def _build_reverse_pair_map(tgt_idx: np.ndarray, src_idx: np.ndarray) -> np.ndarray:
    """Return ``rev[k] = index of (src[k], tgt[k])`` or ``-1`` if absent."""
    n_p = int(tgt_idx.size)
    if n_p == 0:
        return np.zeros(0, dtype=np.int64)
    t_arr, s_arr = np.asarray(tgt_idx, dtype=np.int64), np.asarray(src_idx,
        dtype=np.int64)
    stride = int(max(int(np.max(t_arr)), int(np.max(s_arr)))) + 1
    keys = t_arr * stride + s_arr
    order = np.argsort(keys)
    sorted_k, rev_k = keys[order], s_arr * stride + t_arr
    pos = np.searchsorted(sorted_k, rev_k)
    valid = (pos < n_p) & (sorted_k[np.minimum(pos, n_p - 1)] == rev_k)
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
        and blocks.dtype in (np.float64, np.complex128)
        and blocks.ndim == 3
        and blocks.shape[1] == blocks.shape[2]
        and bool(np.all(rev >= 0))
    ):
        inp_c = np.ascontiguousarray(blocks)
        out_c = np.empty_like(inp_c)
        _set_mg_omp_threads(int(n_threads))
        _get_mg_loopty_kernel(
            "symmetrize_box_pairs", inp_c.dtype.str,
            parallel=(int(n_threads) != 1 and n_p >= 64),
        )(rev_idx=np.ascontiguousarray(rev, dtype=np.int64), blocks_in=inp_c,
        blocks_out=out_c)
        if in_place:
            blocks[...] = out_c
            return blocks
        return out_c
    out = blocks.copy()
    idx_v = np.nonzero(rev >= 0)[0]
    if idx_v.size > 0:
        out[idx_v] = 0.5 * (blocks[idx_v] + np.swapaxes(blocks[rev[idx_v]], -1, -2))
    return out


def _build_bsr_from_box_pairs(
    blocks: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    n_row_boxes: int, n_col_boxes: int, r_row: int, r_col: int,
) -> sps.bsr_matrix:
    """Pack block list ``(P, r_row, r_col)`` into a compiled SciPy BSR matrix."""
    n_rows, n_cols, n_p = n_row_boxes * r_row, n_col_boxes * r_col, int(tgt_idx.size)
    if n_p == 0:
        return sps.bsr_matrix(
            (np.zeros((0, r_row, r_col), dtype=blocks.dtype),
            np.zeros(0, dtype=np.int32), np.zeros(n_row_boxes + 1, dtype=np.int32)),
            shape=(n_rows, n_cols),
        )
    is_sorted = n_p <= 1 or bool(
        np.all(
            (tgt_idx[:-1] < tgt_idx[1:]) | (
                (tgt_idx[:-1] == tgt_idx[1:]) & (src_idx[:-1] <= src_idx[1:])))
    )
    if is_sorted and blocks.flags["C_CONTIGUOUS"]:
        t_s, s_s, b_s = tgt_idx, np.ascontiguousarray(src_idx,
            dtype=np.int32), blocks
    else:
        order = np.lexsort((src_idx, tgt_idx))
        t_s, s_s, b_s = (
            tgt_idx[order], np.ascontiguousarray(src_idx[order], dtype=np.int32),
            np.ascontiguousarray(blocks[order])
        )
    indptr = np.zeros(n_row_boxes + 1, dtype=np.int32)
    np.cumsum(np.bincount(t_s, minlength=n_row_boxes), out=indptr[1:])
    return sps.bsr_matrix((b_s, s_s, indptr), shape=(n_rows, n_cols))


def _eval_list2_skel_kernels(
    skel_coords: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    n_boxes: int, spec: MultigridKernelSpec, *,
    need_sl: bool, need_dl: bool, dt: np.dtype[Any], chunk_size: int = 1024,
) -> tuple[sps.bsr_matrix | None, tuple[sps.bsr_matrix, ...] | None]:
    """Build sparse BSR skeleton-space List-2 kernel matrices ``G_skel``."""
    n_p, s_pad, dim = int(tgt_idx.size), int(skel_coords.shape[1]), spec.dim
    sl_bsr: sps.bsr_matrix | None = None
    dl_bsr: tuple[sps.bsr_matrix, ...] | None = None
    if need_sl:
        sl_blks = np.zeros((n_p, s_pad, s_pad), dtype=dt)
        for c0 in range(0, n_p, chunk_size):
            c1 = min(n_p, c0 + chunk_size)
            sl_blks[c0:c1] = eval_multigrid_sl_kernel(
                skel_coords[tgt_idx[c0:c1]], skel_coords[src_idx[c0:c1]], spec
            )
        sl_bsr = _build_bsr_from_box_pairs(sl_blks, tgt_idx, src_idx, n_boxes,
            n_boxes, s_pad, s_pad)
    if need_dl:
        dl_blks = [np.zeros((n_p, s_pad, s_pad), dtype=dt) for _ in range(dim)]
        for c0 in range(0, n_p, chunk_size):
            c1 = min(n_p, c0 + chunk_size)
            gy = eval_multigrid_dl_grad_y(
                skel_coords[tgt_idx[c0:c1]], skel_coords[src_idx[c0:c1]], spec
            )
            for a in range(dim):
                dl_blks[a][c0:c1] = gy[..., a]
        dl_bsr = tuple(
            _build_bsr_from_box_pairs(dl_blks[a], tgt_idx, src_idx, n_boxes, n_boxes,
            s_pad, s_pad)
            for a in range(dim)
        )
    return sl_bsr, dl_bsr


def _eval_list2_blocks_batched(
    skel_coords: np.ndarray, monopole_tgt_m: np.ndarray, monopole_src_m: np.ndarray,
    dipole_m: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    spec: MultigridKernelSpec, beta: complex, gamma: complex, dt: np.dtype[Any], *,
    chunk_size: int = 1024, hypersingular_curl_m: np.ndarray | None = None,
    rank1_vec_levels: np.ndarray | None = None, rank1_alpha: float = 0.0,
    use_compiled_c: bool = True, n_threads: int = 0,
) -> np.ndarray:
    """Evaluate 2D/3D real or complex List-2 blocks via Loopty LIR or NumPy."""
    n_p, r_pad = int(tgt_idx.size), int(monopole_tgt_m.shape[1])
    out = np.zeros((n_p, r_pad, r_pad), dtype=dt)
    use_hyper = hypersingular_curl_m is not None
    use_r1 = rank1_vec_levels is not None and abs(rank1_alpha) > 0.0
    use_dl, use_sl = abs(beta) > 0.0, abs(gamma) > 0.0
    if n_p == 0 or (not use_dl and not use_sl and not use_hyper and not use_r1):
        return out

    is_cplx = bool(np.issubdtype(dt, np.complexfloating))
    lib_c = (
        _get_mg_compiled_lib()
        if (use_compiled_c and spec.family in _SCALAR_FAMILY_CODES)
        else None
    )
    if lib_c is not None:
        mt_c = np.ascontiguousarray(monopole_tgt_m, dtype=np.float64)
        a_inv_c, aniso_pref = (
            _aniso_inv_and_pref(spec)
            if spec.family == "anisotropic_diffusion"
            else (None, 0.0)
        )
        ti_c, si_c = np.ascontiguousarray(tgt_idx,
            dtype=np.int64), np.ascontiguousarray(src_idx, dtype=np.int64)
        can_sym = (not use_dl) and ((not use_sl) or bool(np.array_equal(mt_c,
            monopole_src_m)))
        rev_c = _build_reverse_pair_map(ti_c, si_c) if can_sym else None
        r1_c = np.ascontiguousarray(rank1_vec_levels,
            dtype=np.float64) if (use_r1 and rank1_vec_levels is not None) else None
        lib_c.mg_eval_list2_scalar_f64(
            spec.dim, _SCALAR_FAMILY_CODES[spec.family], float(spec.param),
            _mg_arr_f64(None if a_inv_c is None else a_inv_c.ravel()),
            float(aniso_pref),
            complex(beta) if is_cplx else float(beta.real),
            complex(gamma) if is_cplx else float(gamma.real),
            int(use_hyper), int(r1_c.shape[1]) if r1_c is not None else 0,
            float(rank1_alpha), n_p, r_pad, int(skel_coords.shape[1]),
            _mg_arr_i64(ti_c), _mg_arr_i64(si_c), int(rev_c is not None),
            _mg_arr_i64(rev_c),
            _mg_arr_f64(skel_coords), mt_c, _mg_arr_val(monopole_src_m, is_cplx),
            _mg_arr_val(dipole_m if use_dl else None, is_cplx),
            _mg_arr_val(hypersingular_curl_m if use_hyper else None, is_cplx),
            _mg_arr_f64(r1_c), out, int(n_threads),
        )
        return out

    b_val: Any = beta if is_cplx else float(beta.real)
    g_val: Any = gamma if is_cplx else float(gamma.real)
    for c0 in range(0, n_p, chunk_size):
        c1 = min(n_p, c0 + chunk_size)
        ti, si = tgt_idx[c0:c1], src_idx[c0:c1]
        xt, ys, mt = skel_coords[ti], skel_coords[si], monopole_tgt_m[ti]
        acc = np.zeros((c1 - c0, r_pad, r_pad), dtype=dt)
        if use_sl or use_hyper:
            k_sl = eval_multigrid_sl_kernel(xt, ys, spec)
            if use_sl:
                acc += g_val * ((mt @ k_sl) @ np.swapaxes(monopole_src_m[si], -1,
                    -2))
            if use_hyper:
                assert hypersingular_curl_m is not None
                cm_t, cm_s = hypersingular_curl_m[ti], hypersingular_curl_m[si]
                for a in range(spec.dim):
                    acc += (cm_t[:, a] @ k_sl) @ np.swapaxes(cm_s[:, a], -1, -2)
        if use_dl:
            gy, dm_s = eval_multigrid_dl_grad_y(xt, ys, spec), dipole_m[si]
            for a in range(spec.dim):
                acc += b_val * ((mt @ gy[..., a]) @ np.swapaxes(dm_s[:, a], -1, -2))
        if use_r1:
            assert rank1_vec_levels is not None
            acc += rank1_alpha * np.einsum(
                "bki,bkj->bij", rank1_vec_levels[ti], rank1_vec_levels[si],
                optimize=True
            )
        out[c0:c1] = acc
    return out


def _eval_vec_list2_skel_kernels(
    skel_coords: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    n_boxes: int, spec: MultigridKernelSpec, *, chunk_size: int = 512,
) -> tuple[tuple[sps.bsr_matrix, ...], ...]:
    """Build ``d x d`` grid of sparse BSR skeleton-space List-2 SL vector kernels."""
    n_p, s_pad, d = int(tgt_idx.size), int(skel_coords.shape[1]), spec.dim
    sl_blks = [[np.zeros((n_p, s_pad, s_pad)) for _ in range(d)] for _ in range(d)]
    for c0 in range(0, n_p, chunk_size):
        c1 = min(n_p, c0 + chunk_size)
        kv = eval_multigrid_vec_sl_kernel(
            skel_coords[tgt_idx[c0:c1]], skel_coords[src_idx[c0:c1]], spec
        )
        for ci in range(d):
            for cj in range(d):
                sl_blks[ci][cj][c0:c1] = kv[..., ci, cj]
    return tuple(
        tuple(
            _build_bsr_from_box_pairs(sl_blks[ci][cj], tgt_idx, src_idx, n_boxes,
            n_boxes, s_pad, s_pad)
            for cj in range(d)
        )
        for ci in range(d)
    )


def _eval_vec_list2_blocks_batched(
    skel_coords: np.ndarray, mono_sc_tgt: np.ndarray, mono_sc_src: np.ndarray,
    dip_sc: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    spec: MultigridKernelSpec, beta: float, gamma: float, *,
    vec_mono_tgt: np.ndarray | None = None, vec_mono_src: np.ndarray | None = None,
    rank1_vec_levels: np.ndarray | None = None, rank1_alpha: float = 0.0,
    chunk_size: int = 512, use_compiled_c: bool = True, n_threads: int = 0,
) -> np.ndarray:
    """Evaluate 2D/3D vector List-2 blocks ``(P, r_vec, r_vec)`` via LIR or NumPy."""
    n_p, d = int(tgt_idx.size), spec.dim
    use_vm = vec_mono_tgt is not None and vec_mono_src is not None
    r_sc = int(mono_sc_tgt.shape[1])
    r_vec = int(vec_mono_tgt.shape[2]) if (use_vm
        and vec_mono_tgt is not None) else (d * r_sc)
    out = np.zeros((n_p, r_vec, r_vec), dtype=np.float64)
    use_r1 = rank1_vec_levels is not None and abs(rank1_alpha) > 0.0
    use_sl, use_dl = abs(gamma) > 0.0, abs(beta) > 0.0
    if n_p == 0 or (not use_dl and not use_sl and not use_r1):
        return out

    lib_c = _get_mg_compiled_lib() if use_compiled_c else None
    if lib_c is not None:
        r1_c = np.ascontiguousarray(rank1_vec_levels) if (use_r1
            and rank1_vec_levels is not None) else None
        lib_c.mg_eval_list2_vec_f64(
            0 if spec.family == "stokes" else 1,
            float(spec.viscosity if spec.family == "stokes" else spec.shear_modulus),
            float(spec.poisson_ratio), float(beta), float(gamma), int(use_vm),
            int(r1_c.shape[1]) if r1_c is not None else 0, float(rank1_alpha),
            n_p, r_vec, r_sc, int(skel_coords.shape[1]), _mg_arr_i64(tgt_idx),
            _mg_arr_i64(src_idx), _mg_arr_f64(skel_coords), _mg_arr_f64(mono_sc_tgt),
            _mg_arr_f64(mono_sc_src), _mg_arr_f64(dip_sc if use_dl else None),
            _mg_arr_f64(vec_mono_tgt if use_vm else None),
            _mg_arr_f64(vec_mono_src if use_vm else None), _mg_arr_f64(r1_c),
            out, int(n_threads), dim=d,
        )
        return out

    for c0 in range(0, n_p, chunk_size):
        c1 = min(n_p, c0 + chunk_size)
        ti, si = tgt_idx[c0:c1], src_idx[c0:c1]
        xt, ys = skel_coords[ti], skel_coords[si]
        acc = np.zeros((c1 - c0, r_vec, r_vec), dtype=np.float64)
        if use_sl:
            k_sl = eval_multigrid_vec_sl_kernel(xt, ys, spec)
            if use_vm:
                assert vec_mono_tgt is not None and vec_mono_src is not None
                vmt, vms = vec_mono_tgt[ti], vec_mono_src[si]
                for ci in range(d):
                    for cj in range(d):
                        acc += gamma * ((vmt[:, ci] @ k_sl[..., ci,
                            cj]) @ np.swapaxes(vms[:, cj], -1, -2))
            else:
                mt, ms_t = mono_sc_tgt[ti], np.swapaxes(mono_sc_src[si], -1, -2)
                for ci in range(d):
                    for cj in range(d):
                        acc[:, ci::d,
                            cj::d] += gamma * ((mt @ k_sl[..., ci, cj]) @ ms_t)
        if use_dl:
            d_ten, mt, ds = eval_multigrid_vec_dl_tensor(xt, ys,
                spec), mono_sc_tgt[ti], dip_sc[si]
            for ci in range(d):
                for cj in range(d):
                    blk = np.zeros((c1 - c0, r_sc, r_sc), dtype=np.float64)
                    for a in range(d):
                        blk += (mt @ d_ten[..., ci, cj, a]) @ np.swapaxes(ds[:, a],
                            -1, -2)
                    acc[:, ci::d, cj::d] += beta * blk
        if use_r1:
            assert rank1_vec_levels is not None
            acc += rank1_alpha * np.einsum(
                "bki,bkj->bij", rank1_vec_levels[ti], rank1_vec_levels[si],
                optimize=True
            )
        out[c0:c1] = acc
    return out
