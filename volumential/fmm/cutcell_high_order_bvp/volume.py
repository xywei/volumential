# SPDX-License-Identifier: MIT
"""Grid classification, full-box fast evaluation, and 3D cut-cell volume driver."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm._cutcell_core import basis as _cb, greens as _cg
from volumential.fmm.cutcell_high_order_bvp.domains import SmoothDomain3D
from volumential.fmm.cutcell_high_order_bvp.extension import (
    _validate_extension_reg_args,
    fit_legendre_agglomerated_extension,
    fit_naive_monomial_extension,
)
from volumential.fmm.cutcell_high_order_bvp.green import (
    _build_normal_aligned_psol,
    _choose_route,
    _full_box_green_potential,
    direct_interior_green_potential,
    exterior_cap_green_correction,
)
from volumential.fmm.cutcell_high_order_bvp.particular import (
    ParticularSolution,
    polynomial_particular_solution,
)
from volumential.fmm.cutcell_high_order_bvp.quadrature import (
    build_cutcell_boundary_quadrature,
)


if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class VolumePotentialResult3D:
    """Output of :func:`solve_cutcell_volume_potential_3d`."""

    potentials: np.ndarray
    box_width: float
    n_interior_boxes: int
    n_cut_boxes: int
    n_route1_boxes: int
    n_route2_boxes: int
    max_condition_number: float
    min_volume_fraction: float
    max_fit_residual: float = 0.0
    max_divergence_defect: float = 0.0

def _classify_grid_boxes(
    domain: SmoothDomain3D, n_per_axis: int, padding_fraction: float = 0.08, *,
    grid_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    pad = padding_fraction * float(np.max(domain.bbox_max - domain.bbox_min))
    dlo, dhi = domain.bbox_min - pad, domain.bbox_max + pad
    h = float(np.max(dhi - dlo)) / float(n_per_axis)
    off = np.asarray(grid_offset, float)
    if off.shape != (3,):
        raise ValueError(f"grid_offset must have shape (3,), got {off.shape}")
    ph = np.remainder(off, h)
    start = dlo + np.where(
        (ph <= 1e-12 * h) | (ph >= (1.0 - 1e-12) * h), 0.0, ph - h
    )
    cnt = np.maximum(1, np.ceil((dhi - start) / h).astype(np.int64))
    axes = [start[d] + (np.arange(cnt[d], dtype=float) + 0.5) * h for d in range(3)]
    ctrs = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    probe = _cb._grid_3d(np.linspace(-0.5 * h, 0.5 * h, 4))
    pall = (ctrs[:, None, :] + probe[None, :, :]).reshape(-1, 3)
    vall = domain.phi(pall).reshape(len(ctrs), -1)
    gall = np.linalg.norm(domain.grad_phi(pall), axis=1).reshape(len(ctrs), -1)
    margin = 1.15 * np.max(gall, axis=1) * (0.5 * math.sqrt(3.0) * h / 3.0)
    is_int, is_ext = np.max(vall, 1) < -margin, np.min(vall, 1) > margin
    return ctrs, h, is_int, ~(is_int | is_ext)

def _fit_monomial_on_interior_box_with_residual(
    box_center: np.ndarray, box_width: float,
    source_fn: Callable[[np.ndarray], np.ndarray], degree: int,
) -> tuple[np.ndarray, float]:
    s, w = _cb._gl_cube_3d(degree + 1)
    vals = source_fn(box_center[None] + (0.5 * box_width) * s)
    exps = _cb._total_degree_exponents(degree)
    vl = _cb._eval_orthonormal_legendre_3d(s, degree)
    lc = vl.T @ (vals * w)
    res = float(
        np.max(np.abs(vl @ lc - vals)) / max(float(np.max(np.abs(vals))), 1e-30)
    )
    cl = np.zeros((degree + 1,) * 3, float)
    cl[exps[:, 0], exps[:, 1], exps[:, 2]] = lc
    return _cb._apply_mode3(_cb._legendre_to_monomial_1d(degree), cl), res

def _fit_monomial_on_interior_box(
    box_center: np.ndarray, box_width: float,
    source_fn: Callable[[np.ndarray], np.ndarray], degree: int,
) -> np.ndarray:
    return _fit_monomial_on_interior_box_with_residual(
        box_center, box_width, source_fn, degree
    )[0]

def _resolve_cutcell_quadrature_orders(
    domain: SmoothDomain3D, box_width: float, degree: int,
    quad_order: int | None, sinh_n_per: int | None,
    cut_centers: np.ndarray | None = None,
) -> tuple[int, int]:
    bq, bs = max(int(degree) + 4, 12), 14
    if quad_order is not None and sinh_n_per is not None:
        return int(quad_order), int(sinh_n_per)
    h, params, cr = float(box_width), domain.geometry_params, 0.0
    if isinstance(rm := params.get("minor_radius"), int | float):
        rmin = max(float(rm), 1e-30)
        amp = abs(float(v)) if isinstance(v := params.get("wave_amp", 0.0),
                                          int | float) else 0.0
        nw = max(abs(int(v)) if isinstance(v := params.get(k, 0), int | float) else 0
                 for k in ("m", "n"))
        cr = (h / max(rmin - amp, 1e-6 * rmin)) * (1.0 + 0.25 * nw * amp / rmin)
    elif isinstance(rr := params.get("radius"), int | float):
        cr = h / max(float(rr), 1e-30)
    elif cut_centers is not None and len(cut_centers):
        sc = cut_centers[:: max(1, len(cut_centers) // 16)][:16]
        offs = _cb._grid_3d(np.array([-0.5, 0.5]))
        nc = domain.outward_normal(sc)
        ncor = domain.outward_normal((sc[:, None] + h * offs[None]).reshape(-1, 3))
        cr = float(np.max(np.linalg.norm(ncor.reshape(len(sc), 8, 3) - nc[:, None],
                                         axis=2)))
    aq, as_ = (max(bq, 20), max(bs, 20)) if cr > 0.65 else (bq, bs)
    return (
        aq if quad_order is None else int(quad_order),
        as_ if sinh_n_per is None else int(sinh_n_per),
    )

def _eval_point_sources_chunked(
    targets: np.ndarray, src_pts: np.ndarray, src_weights: np.ndarray, kernel: str,
    k_or_kappa: float, *, tgt_chunk: int = 128, src_chunk: int = 16384,
) -> np.ndarray:
    return _cg.eval_point_sources_chunked(
        targets, src_pts, src_weights, kernel, k_or_kappa, sign=-1.0,
        tgt_chunk=tgt_chunk, src_chunk=src_chunk,
    )

def _eval_full_boxes_fast(
    targets: np.ndarray, box_centers: np.ndarray, box_monos: list[np.ndarray],
    box_psols: list[ParticularSolution], box_width: float, kernel: str,
    k_or_kappa: float, *, quad_order: int = 12, near_tol: float = 1.5,
    sinh_n_per: int = 14, flat_quad_order: int | None = None,
    use_flat_sinh: bool = True,
) -> np.ndarray:
    kern = kernel.lower()
    dt = np.complex128 if kern == "helmholtz" else np.float64
    tgts = np.atleast_2d(np.asarray(targets, float))
    out = np.zeros(len(tgts), dt)
    if len(tgts) == 0 or len(box_centers) == 0:
        return out
    h = float(box_width)
    r_near = min(near_tol, 0.9) * math.sqrt(3.0) * h
    r_vfar, kh = max(4.2 * h, 1.35 * r_near), abs(float(k_or_kappa)) * h
    svf, wvf = _cb._gl_cube_3d(max(6, math.ceil(6 + 0.8 * kh)))
    smf, wmf = _cb._gl_cube_3d(max(10, min(quad_order, math.ceil(10 + 1.0 * kh))))
    wvf, wmf = wvf * (0.5 * h) ** 3, wmf * (0.5 * h) ** 3
    rvf, rmf = 0.5 * h * svf, 0.5 * h * smf
    d_mat = _cb._box_dist(
        tgts[:, None, :],
        (box_centers - 0.5 * h)[None], (box_centers + 0.5 * h)[None],
    )
    if np.any(any_vf := np.any(d_mat >= r_vfar, axis=0)):
        vbi = np.nonzero(any_vf)[0]
        vfm = d_mat[:, vbi] >= r_vfar
        vfp = (box_centers[vbi, None, :] + rvf[None, :, :]).reshape(-1, 3)
        vfv = np.vstack(
            [_cb._eval_monomial_3d(box_monos[bi], svf) * wvf for bi in vbi]
        ).reshape(-1)
        nq = len(wvf)
        if float(np.mean(vfm)) > 0.5:
            out += _cg.eval_point_sources_chunked(
                tgts, vfp, vfv, kern, k_or_kappa, sign=-1.0,
                src_chunk=2048, box_mask=vfm, n_per_box=nq,
            )
        else:
            for li in range(len(vbi)):
                if len(ti := np.nonzero(vfm[:, li])[0]):
                    out[ti] += _eval_point_sources_chunked(
                        tgts[ti], vfp[li * nq : (li + 1) * nq],
                        vfv[li * nq : (li + 1) * nq], kern, k_or_kappa,
                    )
    mfm = (d_mat >= r_near) & (d_mat < r_vfar)
    for bi in np.nonzero(np.any(mfm, axis=0))[0]:
        ti = np.nonzero(mfm[:, bi])[0]
        out[ti] += _eval_point_sources_chunked(
            tgts[ti], box_centers[bi][None] + rmf,
            _cb._eval_monomial_3d(box_monos[bi], smf) * wmf, kern, k_or_kappa,
        )
    for bi in np.nonzero(np.any(nm := d_mat < r_near, axis=0))[0]:
        ti = np.nonzero(nm[:, bi])[0]
        out[ti] += _full_box_green_potential(
            tgts[ti], box_centers[bi], h, box_psols[bi], kern, k_or_kappa,
            quad_order=quad_order, near_tol=near_tol, sinh_n_per=sinh_n_per,
            flat_quad_order=flat_quad_order, use_flat_sinh=use_flat_sinh,
        )
    return out

def _init_grid_and_interior(
    domain: SmoothDomain3D, n_per_axis: int, grid_offset,
    source_fn: Callable[[np.ndarray], np.ndarray], degree: int,
    kern: str, k_or_kappa: float, quad_order: int | None, sinh_n_per: int | None,
):
    ctrs, h, is_int, is_cut = _classify_grid_boxes(
        domain, n_per_axis, grid_offset=grid_offset
    )
    int_c, cut_c = ctrs[is_int], ctrs[is_cut]
    qo, so = _resolve_cutcell_quadrature_orders(
        domain, h, degree, quad_order, sinh_n_per, cut_centers=cut_c
    )
    fc: list[np.ndarray] = []
    fm: list[np.ndarray] = []
    fp: list[ParticularSolution] = []
    def _add(bc: np.ndarray) -> float:
        cm, res = _fit_monomial_on_interior_box_with_residual(
            bc, h, source_fn, degree
        )
        fc.append(bc)
        fm.append(cm)
        fp.append(
            polynomial_particular_solution(
                cm, kern, k_or_kappa, box_width=h, center=bc
            )
        )
        return res
    mres = max((_add(bc) for bc in int_c), default=0.0)
    return h, int_c, cut_c, qo, so, fc, fm, fp, _add, mres

def _warn_fit_res(mres: float, noise_floor: float, ctx: str = "") -> None:
    rtol = max(5e-5, 10.0 * float(noise_floor))
    if mres > rtol:
        warnings.warn(
            f"Source fit residual max_fit_residual={mres:.2e} > {rtol:.1e}{ctx}.",
            UserWarning, stacklevel=3,
        )

def solve_cutcell_volume_potential_3d(
    domain: SmoothDomain3D, source_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray, *, n_per_axis: int = 8, degree: int = 8,
    kernel: str = "laplace", k_or_kappa: float = 0.0, route: str = "dual_switch",
    switch_threshold: float = 0.5, quad_order: int | None = None,
    near_tol: float = 1.5, sinh_n_per: int | None = None,
    cond_target: float = 200.0, flat_quad_order: int | None = None,
    cap_quad_order: int | None = None, use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
    extension_method: str = "legendre_agglomerated",
    grid_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    noise_floor: float = 0.0, extension_reg: str = "none",
    sobolev_order: float = 2.0, reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
) -> VolumePotentialResult3D:
    """End-to-end 3D cut-cell free-space volume potential solver."""
    if extension_method not in {"legendre_agglomerated", "naive_monomial"}:
        raise ValueError(f"unsupported extension_method {extension_method!r}")
    _choose_route(route, 0.5, switch_threshold)
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    tgts, kern = np.atleast_2d(np.asarray(targets, float)), kernel.lower()
    h, int_c, cut_c, qo, so, fc, fm, fp, add_in, mres = _init_grid_and_interior(
        domain, n_per_axis, grid_offset, source_fn, degree, kern, k_or_kappa,
        quad_order, sinh_n_per,
    )
    tot = np.zeros(len(tgts), np.complex128 if kern == "helmholtz" else np.float64)
    mcond, mth, mdiv = 0.0, 1.0, 0.0
    ndef = nr1 = nr2 = nac = nfc = 0
    for bc in cut_c:
        bq = build_cutcell_boundary_quadrature(
            bc, h, domain, quad_order=qo, warn_on_defect=False
        )
        mdiv, ndef = max(mdiv, bq.divergence_defect), ndef + int(
            bq.divergence_defect > 1e-9
        )
        if (th := bq.volume_fraction) <= 1e-15:
            continue
        if th >= 1.0 - 1e-15:
            mres, nfc = max(mres, add_in(bc)), nfc + 1
            continue
        nac, mth = nac + 1, min(mth, th)
        fit = (
            fit_naive_monomial_extension(bc, h, domain, source_fn, degree)
            if extension_method == "naive_monomial"
            else fit_legendre_agglomerated_extension(
                bc, h, domain, source_fn, degree, theta_est=th,
                cond_target=cond_target, interior_box_centers=int_c,
                noise_floor=noise_floor, extension_reg=extension_reg,
                sobolev_order=sobolev_order, reg_lambda=reg_lambda,
                max_ext_amp=max_ext_amp, interior_only_reg=True,
            )
        )
        mcond, mres = max(mcond, fit.condition_number), max(mres, fit.fit_residual)
        qkw = {
            "boundary_quad": bq, "quad_order": qo, "near_tol": near_tol,
            "sinh_n_per": so, "flat_quad_order": flat_quad_order,
            "cap_quad_order": cap_quad_order, "use_flat_sinh": use_flat_sinh,
            "use_cap_sinh": use_cap_sinh,
        }
        if _choose_route(route, th, switch_threshold) == "interior":
            tot += direct_interior_green_potential(
                tgts, bc, h, domain, fit.monomial_coeffs, kern, k_or_kappa, **qkw
            )
            nr1 += 1
        else:
            pb = polynomial_particular_solution(
                fit.monomial_coeffs, kern, k_or_kappa, box_width=h, center=bc
            )
            fc.append(bc)
            fm.append(fit.monomial_coeffs)
            fp.append(pb)
            pe = _build_normal_aligned_psol(
                fit.monomial_coeffs, bc, h, bq.exterior_centroid, bq.mean_normal,
                kern, k_or_kappa,
            ) if (1.0 - th < 0.25 and th < 1.0) else pb
            tot += exterior_cap_green_correction(
                tgts, bc, h, domain, pe, kern, k_or_kappa, **qkw
            ).total_correction
            nr2 += 1
    if fc:
        tot += _eval_full_boxes_fast(
            tgts, np.asarray(fc, float), fm, fp, h, kern, k_or_kappa,
            quad_order=qo, near_tol=near_tol, sinh_n_per=so,
            flat_quad_order=flat_quad_order, use_flat_sinh=use_flat_sinh,
        )
    if mdiv > 1e-9:
        warnings.warn(
            f"Cut-cell closure defect max_divergence_defect={mdiv:.2e} > 1.0e-9 "
            f"({ndef} box(es)); refine grid or increase quad_order.",
            UserWarning, stacklevel=2,
        )
    _warn_fit_res(mres, noise_floor, f" (n_per_axis={n_per_axis}, degree={degree})")
    return VolumePotentialResult3D(
        tot, h, len(int_c) + nfc, nac, nr1, nr2, mcond,
        mth if nac > 0 else 1.0, mres, mdiv,
    )
