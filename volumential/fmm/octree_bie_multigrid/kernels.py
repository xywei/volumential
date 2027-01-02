# SPDX-License-Identifier: MIT
"""2D/3D PDE kernels, BSR builders, box-tree/ID, and small-block linalg."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import linalg as sla, sparse as sps

from volumential.fmm._bie_common.dispatch import as_f64, as_i32, as_i64, as_rc
from volumential.fmm._omg_bie_kernels import (
    OMG_BESSEL_K_TABLE,
    ainv9,
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
    native_c_omg_bie_kernel as _get_mg_loopty_kernel,
    set_omg_omp_threads as _set_mg_omp_threads,
)
from volumential.fmm.octree_bie_multigrid.types import (
    MultigridKernelSpec,
    StrongCouplingNorm,
    _mg_arr_f64,
    _mg_arr_val,
)
from volumential.kernels.greens import (
    eval_scalar_dl_grad_y,
    eval_scalar_sl_greens,
    eval_vector_dl_greens_3d,
    eval_vector_dl_tensor_3d,
    eval_vector_sl_greens_3d,
)
from volumential.kernels.special_functions import (
    eval_orthonormal_legendre_basis as _eval_legendre_poly_basis,
)
from volumential.tree.occupied import (
    OccupiedBoxTree,
    build_occupied_box_tree_from_offsets,
)


_SCALAR_FAMILY_CODES = {
    "laplace": 0, "yukawa": 1, "helmholtz": 2, "anisotropic_diffusion": 3,
}


def _cumsum_offs(sizes: np.ndarray) -> np.ndarray:
    offs = np.zeros(int(sizes.size), dtype=np.int64)
    if sizes.size > 1:
        np.cumsum(sizes[:-1], out=offs[1:])
    return offs


def _sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def _vec_far_constants(
    spec: MultigridKernelSpec, beta: float, gamma: float,
) -> tuple[float, float, float, float]:
    d = spec.dim
    if spec.family == "stokes":
        den = (4.0 if d == 2 else 8.0) * math.pi * float(spec.viscosity)
        c3 = (1.0 / math.pi) if d == 2 else (3.0 / (4.0 * math.pi))
        return float(gamma) / den, 1.0, float(beta) * c3, 0.0
    mu, nu = float(spec.shear_modulus), float(spec.poisson_ratio)
    om, om2 = 1.0 - nu, 1.0 - 2.0 * nu
    c3 = (1.0 / (2.0 * math.pi * om)) if d == 2 else (3.0 / (8.0 * math.pi * om))
    return (
        float(gamma) / ((8.0 if d == 2 else 16.0) * math.pi * mu * om),
        3.0 - 4.0 * nu, float(beta) * c3,
        float(beta) * (om2 / ((4.0 if d == 2 else 8.0) * math.pi * om)),
    )


def _aniso_inv_and_pref(spec: MultigridKernelSpec) -> tuple[np.ndarray, float]:
    pde = spec.resolved_aniso_pde
    assert pde.metric_inv is not None
    ai = np.asarray(pde.metric_inv, dtype=np.float64)
    return ai, math.sqrt(float(np.linalg.det(ai))) / (
        (2.0 if spec.dim == 2 else 4.0) * math.pi
    )


def _scalar_aniso_params(
    spec: MultigridKernelSpec,
) -> tuple[np.ndarray | None, float | None]:
    return (
        _aniso_inv_and_pref(spec)
        if spec.family == "anisotropic_diffusion" else (None, None)
    )


def eval_multigrid_sl_kernel(
    x_tgt: np.ndarray, y_src: np.ndarray, spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate 2D/3D single-layer kernel :math:`G(\\mathbf{x} - \\mathbf{y})`."""
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    ai, pf = _scalar_aniso_params(spec)
    pfg = (
        pf * (2.0 * math.pi)
        if (ai is not None and pf is not None and spec.dim == 2) else pf
    )
    return eval_scalar_sl_greens(
        diff, dim=spec.dim, family=spec.family, param=spec.param,
        aniso_metric_inv=ai, aniso_prefactor=pfg,
    )


def eval_multigrid_dl_grad_y(
    x_tgt: np.ndarray, y_src: np.ndarray, spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate 2D/3D dipole/conormal gradient :math:`\\nabla_y G`."""
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    ai, pf = _scalar_aniso_params(spec)
    if ai is not None and pf is not None and spec.dim == 2:
        q = np.einsum("...i,ij,...j->...", diff, ai, diff)
        nz = q > 1e-28
        return diff * np.where(nz, pf / np.where(nz, q, 1.0), 0.0)[..., None]
    return eval_scalar_dl_grad_y(
        diff, dim=spec.dim, family=spec.family, param=spec.param,
        aniso_metric_inv=ai, aniso_prefactor=pf,
    )


def eval_multigrid_dl_kernel(
    x_tgt: np.ndarray, y_src: np.ndarray, n_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate the double-layer kernel ``dG(x - y) / d(nu_y)``."""
    return np.sum(
        eval_multigrid_dl_grad_y(x_tgt, y_src, spec) * n_src[..., None, :, :],
        axis=-1,
    )


def _r2_inv_2d(diff: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.asarray(diff, dtype=np.float64)
    r2 = np.sum(d * d, axis=-1)
    nz = r2 > 1e-28
    sr2 = np.where(nz, r2, 1.0)
    return d, np.where(nz, 1.0 / sr2, 0.0), np.where(nz, -0.5 * np.log(sr2), 0.0)


def _check_vector(spec: MultigridKernelSpec, fn: str) -> None:
    if not spec.is_vector:
        raise ValueError(f"{fn} requires vector kernel, got {spec.family!r}")


def eval_multigrid_vec_sl_kernel(
    x_tgt: np.ndarray, y_src: np.ndarray, spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate 2D/3D vector single-layer kernel (Stokeslet or Kelvinlet)."""
    _check_vector(spec, "eval_multigrid_vec_sl_kernel")
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    mu = float(spec.viscosity if spec.family == "stokes" else spec.shear_modulus)
    nu = float(spec.poisson_ratio)
    if spec.dim == 2:
        d, ir2, mlr = _r2_inv_2d(diff)
        rr = d[..., :, None] * d[..., None, :]
        den = 4.0 if spec.family == "stokes" else 8.0 * (1.0 - nu)
        kap = 1.0 if spec.family == "stokes" else (3.0 - 4.0 * nu)
        return (1.0 / (den * math.pi * mu)) * (
            (kap * mlr)[..., None, None] * np.eye(2) + rr * ir2[..., None, None]
        )
    return eval_vector_sl_greens_3d(diff, family=spec.family, mu=mu, nu=nu)


def eval_multigrid_vec_dl_tensor(
    x_tgt: np.ndarray, y_src: np.ndarray, spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate dipole-separated 2D/3D vector DL tensor :math:`\\mathcal{D}`."""
    _check_vector(spec, "eval_multigrid_vec_dl_tensor")
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    nu = float(spec.poisson_ratio)
    if spec.dim == 2:
        d, ir2, _ = _r2_inv_2d(diff)
        r3 = d[..., :, None, None] * d[..., None, :, None] * d[..., None, None, :]
        if spec.family == "stokes":
            return (1.0 / math.pi) * r3 * (ir2 * ir2)[..., None, None, None]
        e2 = np.eye(2)
        st = (
            e2[:, :, None] * d[..., None, None, :]
            + e2[:, None, :] * d[..., None, :, None]
            - e2[None, :, :] * d[..., :, None, None]
        )
        return (1.0 / (4.0 * math.pi * (1.0 - nu))) * (
            2.0 * r3 * (ir2 * ir2)[..., None, None, None]
            + (1.0 - 2.0 * nu) * st * ir2[..., None, None, None]
        )
    return eval_vector_dl_tensor_3d(diff, family=spec.family, nu=nu)


def eval_multigrid_vec_dl_kernel(
    x_tgt: np.ndarray, y_src: np.ndarray, n_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate 2D/3D vector double-layer kernel (Stresslet / Navier Traction)."""
    _check_vector(spec, "eval_multigrid_vec_dl_kernel")
    if spec.dim == 2:
        return np.einsum(
            "...ija,...a->...ij",
            eval_multigrid_vec_dl_tensor(x_tgt, y_src, spec),
            n_src[..., None, :, :],
        )
    return eval_vector_dl_greens_3d(
        x_tgt[..., :, None, :] - y_src[..., None, :, :], n_src[..., None, :, :],
        family=spec.family, nu=float(spec.poisson_ratio),
    )


def _eval_smooth_pair(
    xt: np.ndarray, xs: np.ndarray, ns: np.ndarray | None, ws: np.ndarray | None,
    spec: MultigridKernelSpec, beta: complex | float, gamma: complex | float,
    dt: np.dtype[Any],
) -> np.ndarray:
    """Evaluate smooth scalar or vector ``(beta D + gamma S) [* ws]`` block."""
    bc, gc = complex(beta), complex(gamma)
    if spec.is_vector:
        d = spec.dim
        out = np.zeros((xt.shape[0], xs.shape[0], d, d), dtype=np.float64)
        if abs(bc) > 0.0 and ns is not None:
            out += float(bc.real) * eval_multigrid_vec_dl_kernel(xt, xs, ns, spec)
        if abs(gc) > 0.0:
            out += float(gc.real) * eval_multigrid_vec_sl_kernel(xt, xs, spec)
        if ws is not None:
            out = (out * ws[None, :, None, None]).transpose(0, 2, 1, 3).reshape(
                d * xt.shape[0], d * xs.shape[0],
            )
        return out
    ic = bool(np.issubdtype(dt, np.complexfloating))
    bv: Any = bc if ic else float(bc.real)
    gv: Any = gc if ic else float(gc.real)
    out = np.zeros((xt.shape[0], xs.shape[0]), dtype=dt)
    if abs(bc) > 0.0 and ns is not None:
        out += bv * eval_multigrid_dl_kernel(xt, xs, ns, spec)
    if abs(gc) > 0.0:
        out += gv * eval_multigrid_sl_kernel(xt, xs, spec)
    return out * ws[None, :] if ws is not None else out


def _build_reverse_pair_map(tgt_idx: np.ndarray, src_idx: np.ndarray) -> np.ndarray:
    n_p = int(tgt_idx.size)
    if n_p == 0:
        return np.zeros(0, dtype=np.int64)
    ta, sa = np.asarray(tgt_idx, np.int64), np.asarray(src_idx, np.int64)
    st = int(max(int(np.max(ta)), int(np.max(sa)))) + 1
    keys = ta * st + sa
    o = np.argsort(keys)
    sk, rk = keys[o], sa * st + ta
    pos = np.searchsorted(sk, rk)
    ok = (pos < n_p) & (sk[np.minimum(pos, n_p - 1)] == rk)
    rev = np.full(n_p, -1, dtype=np.int64)
    rev[ok] = o[pos[ok]]
    return rev


def _symmetrize_box_pair_blocks(
    tgt_idx: np.ndarray, src_idx: np.ndarray, blocks: np.ndarray, *,
    in_place: bool = False, use_compiled_c: bool = True, n_threads: int = 0,
) -> np.ndarray:
    n_p = int(tgt_idx.size)
    if n_p == 0:
        return blocks if in_place else blocks.copy()
    rev = _build_reverse_pair_map(tgt_idx, src_idx)
    if (use_compiled_c and blocks.dtype in (np.float64, np.complex128)
            and blocks.ndim == 3 and blocks.shape[1] == blocks.shape[2]
            and bool(np.all(rev >= 0))):
        ic, oc = np.ascontiguousarray(blocks), np.empty_like(blocks)
        _set_mg_omp_threads(int(n_threads))
        _get_mg_loopty_kernel(
            "symmetrize_box_pairs", ic.dtype.str,
            parallel=(int(n_threads) != 1 and n_p >= 64),
        )(rev_idx=as_i64(rev), blocks_in=ic, blocks_out=oc)
        if in_place:
            blocks[...] = oc
            return blocks
        return oc
    out, iv = blocks.copy(), np.nonzero(rev >= 0)[0]
    if iv.size > 0:
        out[iv] = 0.5 * (blocks[iv] + np.swapaxes(blocks[rev[iv]], -1, -2))
    return out


def _build_bsr_from_box_pairs(
    blocks: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    n_row_boxes: int, n_col_boxes: int, r_row: int, r_col: int,
) -> sps.bsr_matrix:
    nr, nc, n_p = n_row_boxes * r_row, n_col_boxes * r_col, int(tgt_idx.size)
    if n_p == 0:
        return sps.bsr_matrix(
            (np.zeros((0, r_row, r_col), dtype=blocks.dtype),
             np.zeros(0, np.int32), np.zeros(n_row_boxes + 1, np.int32)),
            shape=(nr, nc),
        )
    ok = n_p <= 1 or bool(np.all(
        (tgt_idx[:-1] < tgt_idx[1:])
        | ((tgt_idx[:-1] == tgt_idx[1:]) & (src_idx[:-1] <= src_idx[1:]))
    ))
    if ok and blocks.flags["C_CONTIGUOUS"]:
        ts, ss, bs = tgt_idx, as_i32(src_idx), blocks
    else:
        o = np.lexsort((src_idx, tgt_idx))
        ts, ss, bs = tgt_idx[o], as_i32(src_idx[o]), np.ascontiguousarray(blocks[o])
    ip = np.zeros(n_row_boxes + 1, dtype=np.int32)
    np.cumsum(np.bincount(ts, minlength=n_row_boxes), out=ip[1:])
    return sps.bsr_matrix((bs, ss, ip), shape=(nr, nc))


def _eval_list2_skel_kernels(
    skel_coords: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    n_boxes: int, spec: MultigridKernelSpec, *, need_sl: bool, need_dl: bool,
    dt: np.dtype[Any], chunk_size: int = 1024,
) -> tuple[sps.bsr_matrix | None, tuple[sps.bsr_matrix, ...] | None]:
    n_p, sp, d = int(tgt_idx.size), int(skel_coords.shape[1]), spec.dim
    sl_b = np.zeros((n_p, sp, sp), dt) if need_sl else None
    dl_b = [np.zeros((n_p, sp, sp), dt) for _ in range(d)] if need_dl else None
    for c0 in range(0, n_p, chunk_size):
        xt = skel_coords[tgt_idx[c0 : c0 + chunk_size]]
        ys = skel_coords[src_idx[c0 : c0 + chunk_size]]
        if sl_b is not None:
            sl_b[c0 : c0 + chunk_size] = eval_multigrid_sl_kernel(xt, ys, spec)
        if dl_b is not None:
            gy = eval_multigrid_dl_grad_y(xt, ys, spec)
            for a in range(d):
                dl_b[a][c0 : c0 + chunk_size] = gy[..., a]
    return (
        _build_bsr_from_box_pairs(sl_b, tgt_idx, src_idx, n_boxes, n_boxes, sp, sp)
        if sl_b is not None else None,
        tuple(
            _build_bsr_from_box_pairs(
                dl_b[a], tgt_idx, src_idx, n_boxes, n_boxes, sp, sp,
            ) for a in range(d)
        ) if dl_b is not None else None,
    )


def _eval_list2_blocks_batched(
    skel_coords: np.ndarray, monopole_tgt_m: np.ndarray, monopole_src_m: np.ndarray,
    dipole_m: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    spec: MultigridKernelSpec, beta: complex, gamma: complex, dt: np.dtype[Any], *,
    chunk_size: int = 1024, hypersingular_curl_m: np.ndarray | None = None,
    rank1_vec_levels: np.ndarray | None = None, rank1_alpha: float = 0.0,
    use_compiled_c: bool = True, n_threads: int = 0,
) -> np.ndarray:
    n_p, rp = int(tgt_idx.size), int(monopole_tgt_m.shape[1])
    out = np.zeros((n_p, rp, rp), dtype=dt)
    uh = hypersingular_curl_m is not None
    ur1 = rank1_vec_levels is not None and abs(rank1_alpha) > 0.0
    udl, usl = abs(beta) > 0.0, abs(gamma) > 0.0
    if n_p == 0 or not (udl or usl or uh or ur1):
        return out
    ic = bool(np.issubdtype(dt, np.complexfloating))
    lib = (
        _get_mg_compiled_lib()
        if (use_compiled_c and spec.family in _SCALAR_FAMILY_CODES) else None
    )
    if lib is not None:
        mtc, (aic, ap) = as_f64(monopole_tgt_m), _scalar_aniso_params(spec)
        tic, sic = as_i64(tgt_idx), as_i64(src_idx)
        sym = (not udl) and ((not usl) or bool(np.array_equal(mtc, monopole_src_m)))
        rev = _build_reverse_pair_map(tic, sic) if sym else None
        r1c = as_f64(rank1_vec_levels) if ur1 else None
        sp, ch = int(skel_coords.shape[1]), min(n_p, 64)
        lib.run_chunks(
            "eval_list2_scalar", n_p, ch, n_threads, "pair_start", is_complex=ic,
            dim=spec.dim, family_code=_SCALAR_FAMILY_CODES[spec.family],
            param=float(spec.param), a_inv=ainv9(aic), aniso_pref=float(ap or 0.0),
            k_tbl=OMG_BESSEL_K_TABLE,
            beta=complex(beta) if ic else float(beta.real),
            gamma=complex(gamma) if ic else float(gamma.real),
            use_hyper=int(uh), r1_n_comp=int(r1c.shape[1]) if r1c is not None else 0,
            r1_alpha=float(rank1_alpha), has_rev_pair=int(rev is not None),
            tgt_idx=tic, src_idx=sic, rev_pair_idx=rev if rev is not None else tic,
            skel_coords=as_f64(skel_coords), mono_tgt=mtc,
            mono_src=as_rc(monopole_src_m, ic),
            dip_src=_mg_arr_val(dipole_m if udl else None, ic).ravel(),
            curl_m=_mg_arr_val(hypersingular_curl_m if uh else None, ic).ravel(),
            r1_vecs=_mg_arr_f64(r1c).ravel(),
            k_sl_ws=np.empty(max(1, ch * sp * sp if (usl or uh) else 1), dt),
            dl_f_ws=np.empty(max(1, ch * sp * sp if udl else 1), dt),
            tr_ws=np.empty(max(1, ch * sp), dt), out_blocks=out,
        )
        return out
    bv: Any = beta if ic else float(beta.real)
    gv: Any = gamma if ic else float(gamma.real)
    for c0 in range(0, n_p, chunk_size):
        ti, si = tgt_idx[c0 : c0 + chunk_size], src_idx[c0 : c0 + chunk_size]
        xt, ys, mt = skel_coords[ti], skel_coords[si], monopole_tgt_m[ti]
        acc = np.zeros((ti.size, rp, rp), dtype=dt)
        if usl or uh:
            ksl = eval_multigrid_sl_kernel(xt, ys, spec)
            if usl:
                acc += gv * ((mt @ ksl) @ np.swapaxes(monopole_src_m[si], -1, -2))
            if uh and hypersingular_curl_m is not None:
                ct, cs = hypersingular_curl_m[ti], hypersingular_curl_m[si]
                for a in range(spec.dim):
                    acc += (ct[:, a] @ ksl) @ np.swapaxes(cs[:, a], -1, -2)
        if udl:
            gy, ds = eval_multigrid_dl_grad_y(xt, ys, spec), dipole_m[si]
            for a in range(spec.dim):
                acc += bv * ((mt @ gy[..., a]) @ np.swapaxes(ds[:, a], -1, -2))
        if ur1 and rank1_vec_levels is not None:
            acc += rank1_alpha * np.einsum(
                "bki,bkj->bij", rank1_vec_levels[ti], rank1_vec_levels[si],
            )
        out[c0 : c0 + chunk_size] = acc
    return out


def _eval_vec_list2_skel_kernels(
    skel_coords: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    n_boxes: int, spec: MultigridKernelSpec, *, chunk_size: int = 512,
) -> tuple[tuple[sps.bsr_matrix, ...], ...]:
    n_p, sp, d = int(tgt_idx.size), int(skel_coords.shape[1]), spec.dim
    slb = np.zeros((d, d, n_p, sp, sp))
    for c0 in range(0, n_p, chunk_size):
        slb[:, :, c0 : c0 + chunk_size] = eval_multigrid_vec_sl_kernel(
            skel_coords[tgt_idx[c0 : c0 + chunk_size]],
            skel_coords[src_idx[c0 : c0 + chunk_size]], spec,
        ).transpose(3, 4, 0, 1, 2)
    return tuple(
        tuple(
            _build_bsr_from_box_pairs(
                as_f64(slb[ci, cj]), tgt_idx, src_idx, n_boxes, n_boxes, sp, sp,
            ) for cj in range(d)
        ) for ci in range(d)
    )


def _eval_vec_list2_blocks_batched(
    skel_coords: np.ndarray, mono_sc_tgt: np.ndarray, mono_sc_src: np.ndarray,
    dip_sc: np.ndarray, tgt_idx: np.ndarray, src_idx: np.ndarray,
    spec: MultigridKernelSpec, beta: float, gamma: float, *,
    vec_mono_tgt: np.ndarray | None = None, vec_mono_src: np.ndarray | None = None,
    rank1_vec_levels: np.ndarray | None = None, rank1_alpha: float = 0.0,
    chunk_size: int = 512, use_compiled_c: bool = True, n_threads: int = 0,
) -> np.ndarray:
    n_p, d = int(tgt_idx.size), spec.dim
    uvm = vec_mono_tgt is not None and vec_mono_src is not None
    rsc = int(mono_sc_tgt.shape[1])
    rv = int(vec_mono_tgt.shape[2]) if uvm and vec_mono_tgt is not None else d * rsc
    out = np.zeros((n_p, rv, rv), dtype=np.float64)
    ur1 = rank1_vec_levels is not None and abs(rank1_alpha) > 0.0
    usl, udl = abs(gamma) > 0.0, abs(beta) > 0.0
    if n_p == 0 or not (udl or usl or ur1):
        return out
    lib = _get_mg_compiled_lib() if use_compiled_c else None
    if lib is not None:
        r1c = as_f64(rank1_vec_levels) if ur1 else None
        mu = float(spec.viscosity if spec.family == "stokes" else spec.shear_modulus)
        sp, ch = int(skel_coords.shape[1]), min(n_p, 64)
        lib.run_chunks(
            "eval_list2_vec", n_p, ch, n_threads, "pair_start", dim=d,
            vec_family=0 if spec.family == "stokes" else 1, mu=mu,
            nu=float(spec.poisson_ratio), beta=float(beta), gamma=float(gamma),
            use_vec_m=int(uvm),
            r1_n_comp=int(r1c.shape[1]) if r1c is not None else 0,
            r1_alpha=float(rank1_alpha), tgt_idx=as_i64(tgt_idx),
            src_idx=as_i64(src_idx), skel_coords=as_f64(skel_coords),
            mono_sc_tgt=as_f64(mono_sc_tgt), mono_sc_src=as_f64(mono_sc_src),
            dip_sc_src=_mg_arr_f64(dip_sc if udl else None).ravel(),
            vec_mono_tgt=_mg_arr_f64(vec_mono_tgt if uvm else None).ravel(),
            vec_mono_src=_mg_arr_f64(vec_mono_src if uvm else None).ravel(),
            r1_vecs=_mg_arr_f64(r1c).ravel(),
            k_sl_ws=np.empty(max(1, ch * sp * sp * d * d if usl else 1)),
            tmp_ws=np.empty(max(1, ch * sp * (rv if uvm else 1) if usl else 1)),
            g_dl_ws=np.empty(max(1, ch * d * d * sp * rsc if udl else 1)),
            out_blocks=out,
        )
        return out
    for c0 in range(0, n_p, chunk_size):
        ti, si = tgt_idx[c0 : c0 + chunk_size], src_idx[c0 : c0 + chunk_size]
        xt, ys = skel_coords[ti], skel_coords[si]
        acc = np.zeros((ti.size, rv, rv), dtype=np.float64)
        if usl:
            ksl = eval_multigrid_vec_sl_kernel(xt, ys, spec)
            if uvm and vec_mono_tgt is not None and vec_mono_src is not None:
                vmt, vms = vec_mono_tgt[ti], vec_mono_src[si]
                for ci in range(d):
                    for cj in range(d):
                        acc += gamma * (
                            (vmt[:, ci] @ ksl[..., ci, cj])
                            @ np.swapaxes(vms[:, cj], -1, -2)
                        )
            else:
                mt, mst = mono_sc_tgt[ti], np.swapaxes(mono_sc_src[si], -1, -2)
                for ci in range(d):
                    for cj in range(d):
                        acc[:, ci::d, cj::d] += gamma * (
                            (mt @ ksl[..., ci, cj]) @ mst
                        )
        if udl:
            dt_t, mt, ds = (
                eval_multigrid_vec_dl_tensor(xt, ys, spec),
                mono_sc_tgt[ti], dip_sc[si],
            )
            for ci in range(d):
                for cj in range(d):
                    acc[:, ci::d, cj::d] += beta * sum(
                        ((mt @ dt_t[..., ci, cj, a]) @ np.swapaxes(ds[:, a], -1, -2)
                         for a in range(d)),
                        np.zeros((ti.size, rsc, rsc)),
                    )
        if ur1 and rank1_vec_levels is not None:
            acc += rank1_alpha * np.einsum(
                "bki,bkj->bij", rank1_vec_levels[ti], rank1_vec_levels[si],
            )
        out[c0 : c0 + chunk_size] = acc
    return out


def _rank_revealing_orthonormal_basis(
    mat: np.ndarray, *, tol: float = 1e-10, max_rank: int | None = None,
) -> np.ndarray:
    if mat.size == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, s, _ = sla.svd(mat, full_matrices=False, check_finite=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    rk = max(1, int(np.sum(s > tol * s[0])))
    return as_f64(
        u[:, : min(rk if max_rank is None else min(rk, int(max_rank)), u.shape[1])]
    )


def _scale_points_isotropically(pts: np.ndarray) -> np.ndarray:
    if pts.shape[0] <= 1:
        return np.zeros_like(pts, dtype=np.float64)
    lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
    return (pts - 0.5 * (lo + hi)[None, :]) / max(float(np.max(0.5 * (hi - lo))), 1e-12)  # noqa: E501


def _qr_piv_solve(
    a_t: np.ndarray, piv: np.ndarray, rank: int,
) -> tuple[np.ndarray | None, float]:
    qr1: Any = sla.qr(a_t[:, piv[:rank]], mode="economic", check_finite=False)
    q1, r11 = qr1[0], qr1[1]
    d11 = np.abs(np.diag(r11))
    if float(np.min(d11)) <= 1e-13 * max(float(d11[0]), 1e-30):
        return None, -1e300
    ld = float(np.sum(np.log(np.maximum(d11, 1e-300))))
    try:
        return sla.solve_triangular(
            r11, q1.T @ a_t[:, piv[rank:]], lower=False, check_finite=False,
        ), ld
    except sla.LinAlgError:
        return None, -1e300


def _bounded_skeleton_id(
    v_mat: np.ndarray, *, tol: float = 1e-4, max_entry: float = 2.0,
    max_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    npts, m = v_mat.shape
    if npts == 0:
        return np.zeros(0, np.int64), np.zeros((0, 0), np.float64)
    if npts == 1 or m == 0:
        return np.array([0], np.int64), np.ones((npts, 1), np.float64)
    a_t = as_f64(v_mat.T)
    qr0: Any = sla.qr(a_t, pivoting=True, mode="economic", check_finite=False)
    r0, piv0 = qr0[1], np.asarray(qr0[2], np.int64).copy()
    dr = np.abs(np.diag(r0))
    if dr.size == 0 or float(dr[0]) <= 0.0:
        return np.array([0], np.int64), np.ones((npts, 1), np.float64)
    rk = min(
        max(1, int(np.sum(dr > float(tol) * float(dr[0])))),
        int(max_rank) if max_rank is not None else npts, npts, m,
    )
    if rk >= npts:
        return np.arange(npts, dtype=np.int64), np.eye(npts, dtype=np.float64)
    fb, piv, fast, t_mat = (
        max(1.05, float(max_entry)), piv0.copy(), False, np.zeros((rk, npts - rk)),
    )
    d0 = np.abs(np.diag(r0[:rk, :rk]))
    if float(np.min(d0)) > 1e-13 * max(float(d0[0]), 1e-30):
        try:
            tt = sla.solve_triangular(
                r0[:rk, :rk], r0[:rk, rk:], lower=False, check_finite=False,
            )
            if tt.size == 0 or float(np.max(np.abs(tt))) <= fb:
                t_mat, fast = tt, True
        except sla.LinAlgError:
            pass
    while (not fast) and rk >= 1:
        if rk >= npts:
            return np.arange(npts, dtype=np.int64), np.eye(npts, dtype=np.float64)
        tc, ld = _qr_piv_solve(a_t, piv, rk)
        if tc is None:
            rk, piv = rk - 1, piv0.copy()
            continue
        t_mat = tc
        if t_mat.size == 0 or float(np.max(np.abs(t_mat))) <= fb:
            break
        ok, nrem = False, npts - rk
        for _ in range(max(8, 4 * rk)):
            i_s, j_s = divmod(int(np.argmax(np.abs(t_mat))), nrem)
            if abs(float(t_mat[i_s, j_s])) <= fb:
                ok = True
                break
            cand = piv.copy()
            cand[i_s], cand[rk + j_s] = cand[rk + j_s], cand[i_s]
            tn, ldn = _qr_piv_solve(a_t, cand, rk)
            if tn is None or ldn <= ld + 1e-10:
                break
            piv, ld, t_mat = cand, ldn, tn
            if float(np.max(np.abs(t_mat))) <= fb:
                ok = True
                break
        if ok or (t_mat.size > 0 and float(np.max(np.abs(t_mat))) <= fb):
            break
        rk, piv = rk - 1, piv0.copy()
    sk, ip = np.ascontiguousarray(piv[:rk], np.int64), np.zeros((npts, rk))
    ip[sk, np.arange(rk)] = 1.0
    if rk < npts:
        ip[piv[rk:], :] = t_mat.T
    return sk, as_f64(ip)


def _batched_bounded_skeleton_id(
    pts_list: Sequence[np.ndarray], s_idx: tuple[tuple[int, ...], ...],
    s_deg: int, *,
    tol: float = 1e-4, max_entry: float = 2.0, max_rank: int | None = None,
    use_compiled_c: bool = True, n_threads: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    nb = len(pts_list)
    if nb == 0:
        return [], [], 0.0
    dim = int(pts_list[0].shape[1]) if pts_list[0].ndim == 2 else 3
    effr = len(s_idx) if max_rank is None else min(int(max_rank), len(s_idx))
    lib = (
        _get_mg_compiled_lib()
        if (use_compiled_c and s_deg <= 20 and dim in (2, 3) and nb >= 4) else None
    )
    if lib is not None:
        cnt = np.array([int(p.shape[0]) for p in pts_list], np.int64)
        ps = _cumsum_offs(cnt)
        pe = ps + cnt
        px = (
            as_f64(np.vstack([p for p in pts_list if p.shape[0] > 0]))
            if int(pe[-1]) > 0 else np.zeros((1, dim))
        )
        rk_cap = max(1, effr)
        isz = cnt * np.minimum(cnt, rk_cap)
        io = _cumsum_offs(isz)
        oip, ork = np.zeros(max(1, int(np.sum(isz)))), np.zeros(nb, np.int64)
        osk = np.zeros((nb, rk_cap), np.int64)
        me = lib.skel_id(
            dim=dim, s_deg=int(s_deg), multi_idx=as_i32(s_idx).ravel(),
            pts_starts=ps, pts_ends=pe, pts_xyz=px, tol=float(tol),
            max_entry=float(max_entry), max_rank=effr, s_cap=rk_cap,
            out_ranks=ork, out_skel_idx=osk, interp_offsets=io,
            out_interp=oip, n_threads=int(n_threads),
        )
        return (
            [osk[b, : int(ork[b])].copy() if int(cnt[b]) and int(ork[b])
             else np.zeros(0, np.int64) for b in range(nb)],
            [oip[int(io[b]) : int(io[b]) + int(cnt[b] * ork[b])].reshape(
                int(cnt[b]), int(ork[b]),
            ).copy() if int(cnt[b]) and int(ork[b]) else np.zeros((0, 0))
             for b in range(nb)],
            me,
        )
    sko, ipo, me_f = [], [], 0.0
    for xb in pts_list:
        if xb.shape[0] == 0:
            sko.append(np.zeros(0, np.int64))
            ipo.append(np.zeros((0, 0)))
            continue
        sk, ip = _bounded_skeleton_id(
            _eval_legendre_poly_basis(_scale_points_isotropically(xb), s_idx, s_deg),
            tol=tol, max_entry=max_entry, max_rank=effr,
        )
        if ip.size > 0:
            me_f = max(me_f, float(np.max(np.abs(ip))))
        sko.append(sk)
        ipo.append(ip)
    return sko, ipo, me_f


def _near_offsets_for_spec(spec: MultigridKernelSpec) -> np.ndarray:
    if spec.family != "anisotropic_diffusion":
        return np.array(
            list(itertools.product((-1, 0, 1), repeat=spec.dim)), np.int64,
        )
    pde = spec.resolved_aniso_pde
    assert pde.metric_inv is not None
    mi = as_f64(pde.metric_inv)
    emin = float(np.min(np.linalg.eigvalsh(mi)))
    if spec.dim == 2:
        c2 = np.array(list(itertools.product((-0.5, 0.5), repeat=2)), np.float64)
        th = float(pde.mac_ratio) * float(
            np.sqrt(np.max(np.einsum("ni,ij,nj->n", c2, mi, c2)))
        )
        mk = max(2, math.ceil(th / math.sqrt(emin)) + 1)
        return np.asarray([
            (dx, dy) for dx in range(-mk, mk + 1) for dy in range(-mk, mk + 1)
            if max(abs(dx), abs(dy)) < 2
            or math.sqrt(float(np.array([dx, dy]) @ mi @ np.array([dx, dy]))) < th
        ], np.int64)
    mk = max(2, math.ceil(pde.mac_ratio * pde.box_circumradius_metric() / math.sqrt(emin)) + 1)  # noqa: E501
    return np.asarray([
        pt for pt in itertools.product(range(-mk, mk + 1), repeat=3)
        if not pde.is_well_separated(np.array(pt, np.float64))
    ], np.int64)


def build_occupied_box_tree(
    nodes: np.ndarray, spec: MultigridKernelSpec, *, max_leaf_nodes: int = 64,
    max_bottom_boxes: int = 64, max_tree_depth: int = 8,
    leaf_depth: int | None = None, min_coarse_levels: int = 1,
) -> OccupiedBoxTree:
    """Build a sparse occupied 2D quadtree or 3D octree over boundary *nodes*."""
    return build_occupied_box_tree_from_offsets(
        nodes, dim=spec.dim, near_offsets=_near_offsets_for_spec(spec),
        max_leaf_nodes=max_leaf_nodes, max_bottom_boxes=max_bottom_boxes,
        max_tree_depth=max_tree_depth, leaf_depth=leaf_depth,
        min_coarse_levels=min_coarse_levels,
    )


def _pack_sq(
    mats: Sequence[np.ndarray], dt: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sz = np.array([int(m.shape[0]) for m in mats], np.int64)
    sq, offs = sz * sz, _cumsum_offs(sz * sz)
    flat = np.empty(max(1, int(np.sum(sq))), dtype=dt)
    for p, m in enumerate(mats):
        s, o = int(sz[p]), int(offs[p])
        if s > 0:
            flat[o : o + s * s] = np.ascontiguousarray(m, dtype=dt).ravel()
    return sz, offs, flat


def _spd_eigh_floor(work: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    ev, evec = sla.eigh(work, check_finite=False)
    sc = max(float(np.max(np.abs(ev))) if ev.size > 0 else 1.0, 1.0)
    return ev, evec, max(1e-12 * sc, 1e-15)


def _safe_ras_own_rows(mat: np.ndarray, o0: int, o1: int) -> np.ndarray:
    n, no = mat.shape[0], o1 - o0
    if n == 0 or no <= 0:
        return np.zeros((max(no, 0), n), dtype=mat.dtype)
    rhs = np.zeros((n, no), dtype=mat.dtype)
    rhs[o0:o1, :] = np.eye(no, dtype=mat.dtype)
    try:
        sol = sla.solve(mat.T, rhs, check_finite=False)
        if np.all(np.isfinite(sol)):
            return np.ascontiguousarray(sol.T)
    except sla.LinAlgError:
        pass
    return np.ascontiguousarray(
        np.asarray(sla.pinv(mat, rtol=1e-12, check_finite=False))[o0:o1, :]
    )


def _safe_invert_small_block(
    mat: np.ndarray, *, symmetrize: bool = False,
) -> np.ndarray:
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    sym = symmetrize and not np.iscomplexobj(mat)
    work = _sym(mat) if sym else mat
    try:
        inv = sla.inv(work, check_finite=False)
        if np.all(np.isfinite(inv)):
            return _sym(inv) if sym else inv
    except sla.LinAlgError:
        pass
    inv = np.asarray(sla.pinv(work, rtol=1e-12, check_finite=False))
    return _sym(inv) if sym else inv


def _safe_invert_spd_block(mat: np.ndarray) -> np.ndarray:
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    work = _sym(mat)
    try:
        inv = sla.cho_solve(
            sla.cho_factor(work, lower=True, check_finite=False),
            np.eye(work.shape[0]), check_finite=False,
        )
        if np.all(np.isfinite(inv)):
            return _sym(inv)
    except sla.LinAlgError:
        pass
    ev, evec, fl = _spd_eigh_floor(work)
    return _sym((evec / np.maximum(ev, fl)[None, :]) @ evec.T)


def _safe_invert_spd_pinv_block(
    mat: np.ndarray, *, rtol: float = 1e-11,
) -> np.ndarray:
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    work = _sym(mat)
    ev, evec = sla.eigh(work, check_finite=False)
    me = float(np.max(ev)) if ev.size > 0 else 0.0
    if me <= 1e-30:
        return np.zeros_like(work)
    cut = max(float(rtol) * me, 1e-15)
    w = np.where(ev > cut, 1.0 / np.maximum(ev, cut), 0.0)
    return _sym((evec * w[None, :]) @ evec.T)


def _safe_spd_cholesky_factor(mat: np.ndarray) -> np.ndarray:
    if int(mat.shape[0]) == 0:
        return np.zeros((0, 0), np.float64)
    work = _sym(mat)
    try:
        lm = sla.cholesky(work, lower=True, check_finite=False)
        if np.all(np.isfinite(lm)):
            return lm
    except sla.LinAlgError:
        pass
    ev, evec, fl = _spd_eigh_floor(work)
    return sla.cholesky(
        _sym((evec * np.maximum(ev, fl)[None, :]) @ evec.T),
        lower=True, check_finite=False,
    )


def _compute_block_norm(blk: np.ndarray, norm_kind: StrongCouplingNorm) -> float:
    return 0.0 if blk.size == 0 else float(
        np.linalg.norm(blk, ord=("fro" if norm_kind == "frobenius" else 2))
    )


def _batch_ras_own_rows(
    mats: Sequence[np.ndarray], own_slices: Sequence[tuple[int, int]], *,
    use_compiled_c: bool = True, n_threads: int = 0,
) -> list[np.ndarray]:
    np_ = len(mats)
    if np_ == 0:
        return []
    sq = all(m.ndim == 2 and m.shape[0] == m.shape[1] for m in mats)
    lib = _get_mg_compiled_lib() if (use_compiled_c and sq and np_ >= 2) else None
    if lib is None:
        return [
            _safe_ras_own_rows(m, sl[0], sl[1])
            for m, sl in zip(mats, own_slices, strict=True)
        ]
    dt: Any = np.complex128 if any(np.iscomplexobj(m) for m in mats) else np.float64
    sz, io, ifl = _pack_sq(mats, dt)
    os_ = np.array([int(sl[0]) for sl in own_slices], np.int64)
    oe_ = np.array([int(sl[1]) for sl in own_slices], np.int64)
    no = np.maximum(oe_ - os_, 0)
    oo = _cumsum_offs(no * sz)
    ofl, fl = np.empty(max(1, int(np.sum(no * sz))), dtype=dt), np.zeros(np_, np.int32)  # noqa: E501
    lib.mg_batch_ras_own_rows_f64(
        np_, sz, os_, oe_, io, oo, ifl, ofl, fl, int(n_threads),
    )
    return [
        np.zeros((int(no[p]), int(sz[p])), dtype=dt)
        if int(sz[p]) == 0 or int(no[p]) == 0 else (
            ofl[int(oo[p]) : int(oo[p]) + int(no[p] * sz[p])].reshape(
                int(no[p]), int(sz[p]),
            ).copy() if int(fl[p]) == 0
            else _safe_ras_own_rows(m, int(os_[p]), int(oe_[p]))
        ) for p, m in enumerate(mats)
    ]


def _batch_invert_blocks(
    blocks: Sequence[np.ndarray], *, symmetrize: bool = False,
    use_compiled_c: bool = True, n_threads: int = 0,
) -> list[np.ndarray]:
    nb = len(blocks)
    if nb == 0:
        return []
    sq = all(b.ndim == 2 and b.shape[0] == b.shape[1] for b in blocks)
    lib = _get_mg_compiled_lib() if (use_compiled_c and sq and nb >= 4) else None
    if lib is None:
        return [_safe_invert_small_block(b, symmetrize=symmetrize) for b in blocks]
    ic = any(np.iscomplexobj(b) for b in blocks)
    dt: Any = np.complex128 if ic else np.float64
    se = bool(symmetrize and not ic)
    sz, offs, ifl = _pack_sq(blocks, dt)
    ofl, fl = np.empty_like(ifl), np.zeros(nb, np.int32)
    lib.mg_batch_invert_blocks_f64(
        nb, sz, offs, ifl, ofl, fl, int(se), int(n_threads),
    )
    out = []
    for b, blk in enumerate(blocks):
        s = int(sz[b])
        if s == 0:
            out.append(np.zeros((0, 0), dtype=dt))
        elif int(fl[b]) == 0:
            ib = ofl[int(offs[b]) : int(offs[b]) + s * s].reshape(s, s).copy()
            out.append(_sym(ib) if se else ib)
        else:
            out.append(
                _safe_invert_spd_block(blk) if se
                else _safe_invert_small_block(blk, symmetrize=False)
            )
    return out


def _apply_csr_gs_sweep(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
    diag_inv: np.ndarray, rhs: np.ndarray, omega: float, direction: int, *,
    use_compiled_c: bool = True,
) -> np.ndarray:
    n = int(rhs.shape[0])
    if n == 0:
        return np.zeros(0, dtype=rhs.dtype)
    ic = any(np.iscomplexobj(a) for a in (rhs, data, diag_inv))
    dt: Any = np.complex128 if ic else np.float64
    lib, u = (_get_mg_compiled_lib() if use_compiled_c else None), np.zeros(n, dt)
    if lib is not None:
        ipc = as_i32(indptr[: n + 1])
        nnz = max(int(ipc[-1]), 0)
        lib.call(
            "csr_gs_sweep", is_complex=ic, indptr=ipc, indices=as_i32(indices[:nnz]),
            data=as_rc(data[:nnz], ic), diag_inv=as_rc(diag_inv[:n], ic),
            omega=float(omega), direction=int(direction),
            rhs=as_rc(rhs[:n], ic), u=u,
        )
        return u
    for i in range(n) if direction >= 0 else range(n - 1, -1, -1):
        di = diag_inv[i]
        if abs(di) == 0.0:
            continue
        acc = rhs[i]
        for p in range(int(indptr[i]), int(indptr[i + 1])):
            j = int(indices[p])
            if (direction >= 0 and j < i) or (direction < 0 and j > i):
                acc = acc - data[p] * u[j]
        u[i] = omega * di * acc
    return u


def _estimate_spd_smoother_omega(
    n_dim: int, apply_a: Callable[[np.ndarray], np.ndarray],
    apply_s_unit: Callable[[np.ndarray], np.ndarray], omega_req: float, *,
    max_steps: int = 16, seed: int = 1729,
) -> float:
    if n_dim <= 0:
        return float(omega_req)
    v = np.random.default_rng(seed).standard_normal(n_dim)
    av = np.asarray(apply_a(v), np.float64).ravel()
    na = float(np.dot(v, av))
    if not np.isfinite(na) or na <= 1e-30:
        return float(omega_req)
    qc, aqc = v / math.sqrt(na), av / math.sqrt(na)
    qb, aqb, als, bts, bp = [qc], [aqc], [], [], 0.0
    for _ in range(min(max_steps, n_dim)):
        z = np.asarray(apply_s_unit(aqc), np.float64).ravel()
        ak = float(np.dot(aqc, z))
        if not np.isfinite(ak) or ak <= 0.0:
            break
        als.append(ak)
        r = z - ak * qc - (bp * qb[-2] if len(qb) >= 2 else 0.0)
        for qj, aqj in zip(qb, aqb, strict=True):
            r = r - float(np.dot(aqj, r)) * qj
        ar = np.asarray(apply_a(r), np.float64).ravel()
        nr2 = float(np.dot(r, ar))
        if not np.isfinite(nr2) or nr2 <= 1e-26 * max(ak * ak, 1.0):
            break
        bk = math.sqrt(nr2)
        bts.append(bk)
        qc, aqc, bp = r / bk, ar / bk, bk
        qb.append(qc)
        aqb.append(aqc)
    if not als:
        return float(omega_req)
    m = len(als)
    tm = np.diag(np.asarray(als, np.float64))
    if m > 1:
        off = np.asarray(bts[: m - 1], np.float64)
        tm += np.diag(off, 1) + np.diag(off, -1)
    lr = float(np.max(sla.eigvalsh(tm, check_finite=False)))
    tl = bts[m - 1] if len(bts) >= m else 0.0
    den = max(lr * (1.15 if m < n_dim else 1.02) + 0.25 * tl, 1.0)
    return float(min(omega_req, 1.6 / den))


def _estimate_complex_smoother_omega(
    n_dim: int, apply_a: Callable[[np.ndarray], np.ndarray],
    apply_s_unit: Callable[[np.ndarray], np.ndarray], omega_req: float, *,
    max_steps: int = 16, seed: int = 1729,
) -> float:
    if n_dim <= 0:
        return float(omega_req)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(n_dim) + 1j * rng.standard_normal(n_dim)
    n0 = float(np.linalg.norm(v0))
    if not np.isfinite(n0) or n0 <= 1e-30:
        return float(omega_req)
    steps, qb = min(max_steps, n_dim), [v0 / n0]
    hm, m = np.zeros((steps + 1, steps), np.complex128), 0
    for k in range(steps):
        w = np.asarray(
            apply_s_unit(np.asarray(apply_a(qb[k]), np.complex128).ravel()),
            np.complex128,
        ).ravel()
        for _ in range(2):
            for j in range(k + 1):
                hjk = complex(np.vdot(qb[j], w))
                hm[j, k] += hjk
                w = w - hjk * qb[j]
        hn = float(np.linalg.norm(w))
        hm[k + 1, k], m = hn, k + 1
        if not np.isfinite(hn) or hn <= 1e-13:
            break
        qb.append(w / hn)
    if m == 0:
        return float(omega_req)
    eg = sla.eigvals(hm[:m, :m], check_finite=False)
    ef = eg[np.isfinite(eg)]
    if ef.size == 0:
        return float(omega_req)
    rr = float(np.max(np.abs(ef)))
    tl = float(abs(hm[m, m - 1])) if m < steps else 0.0
    rb = max(rr * (1.15 if m < n_dim else 1.02) + 0.25 * tl, 1.0)
    return float(max(0.1, min(omega_req, 1.5 / rb)))
