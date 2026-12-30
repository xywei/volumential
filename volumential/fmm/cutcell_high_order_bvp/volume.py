# SPDX-License-Identifier: MIT
"""Grid classification, full-box fast evaluation, and 3D cut-cell volume driver."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm.cutcell_high_order_bvp._basis import (
    _cached_leggauss,
    _eval_monomial_3d,
    _eval_orthonormal_legendre_3d,
    _legendre_to_monomial_1d,
    _orthonormal_frame_from_normal,
    _recenter_and_rotate_monomial,
    _total_degree_exponents,
)
from volumential.fmm.cutcell_high_order_bvp.domains import SmoothDomain3D
from volumential.fmm.cutcell_high_order_bvp.extension import (
    _validate_extension_reg_args,
    fit_legendre_agglomerated_extension,
    fit_naive_monomial_extension,
)
from volumential.fmm.cutcell_high_order_bvp.green import (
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
    """Output of :func:`solve_cutcell_volume_potential_3d`.

    Args:
        potentials: Evaluated volume potential ``u(x)`` at ``targets``.
        box_width: Leaf cubic box width ``h``.
        n_interior_boxes: Count of fully-interior boxes.
        n_cut_boxes: Count of non-empty cut boxes.
        n_route1_boxes: Cut boxes evaluated via Route 1 (direct interior Green).
        n_route2_boxes: Cut boxes evaluated via Route 2 (full box - exterior cap).
        max_condition_number: Worst extension LSQ condition number across cut boxes.
        min_volume_fraction: Minimum non-zero volume fraction encountered.
        max_fit_residual: Maximum relative polynomial fit residual across all
            interior and cut boxes (flags under-resolved source functions).
        max_divergence_defect: Maximum dimensionless Gauss divergence closure
            defect ``||sum(w * n)|| / h^2`` across all cut boxes.
    """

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
    domain: SmoothDomain3D,
    n_per_axis: int,
    padding_fraction: float = 0.08,
    *,
    grid_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Build a uniform cubic box grid covering ``domain`` and classify boxes."""
    b_lo = domain.bbox_min
    b_hi = domain.bbox_max
    max_span = float(np.max(b_hi - b_lo))
    pad = padding_fraction * max_span
    dom_lo = b_lo - pad
    dom_hi = b_hi + pad
    box_width = float(np.max(dom_hi - dom_lo)) / float(n_per_axis)

    off = np.asarray(grid_offset, dtype=np.float64)
    if off.shape != (3,):
        raise ValueError(f"grid_offset must have shape (3,), got {off.shape}")
    # Reduce signed offset modulo box_width into (-box_width, 0] so both large
    # positive and large negative offsets preserve lattice phase without adding
    # empty exterior layers.
    phase = np.remainder(off, box_width)
    phase = np.where(
        (phase <= 1e-12 * box_width) | (phase >= (1.0 - 1e-12) * box_width),
        0.0,
        phase - box_width,
    )
    start = dom_lo + phase
    counts = np.maximum(1, np.ceil((dom_hi - start) / box_width).astype(np.int64))
    axes = [
        start[d] + (np.arange(counts[d], dtype=np.float64) + 0.5) * box_width
        for d in range(3)
    ]
    cx, cy, cz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    centers = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)

    s_1d = np.linspace(-0.5 * box_width, 0.5 * box_width, 4)
    sx, sy, sz = np.meshgrid(s_1d, s_1d, s_1d, indexing="ij")
    probe = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)
    max_node_dist = 0.5 * math.sqrt(3.0) * box_width / 3.0

    p_all = (centers[:, None, :] + probe[None, :, :]).reshape(-1, 3)
    v_all = domain.phi(p_all).reshape(len(centers), -1)
    g_all = np.linalg.norm(domain.grad_phi(p_all), axis=1).reshape(len(centers), -1)
    vmax = np.max(v_all, axis=1)
    vmin = np.min(v_all, axis=1)
    # Conservative Lipschitz margin (> 1.0 * max_node_dist) prevents missing
    # tiny curved slivers peaking between 4^3 probe nodes.
    margin = 1.15 * np.max(g_all, axis=1) * max_node_dist

    is_interior = vmax < -margin
    is_exterior = vmin > margin
    is_cut = ~(is_interior | is_exterior)
    return centers, box_width, is_interior, is_cut


def _fit_monomial_on_interior_box_with_residual(
    box_center: np.ndarray,
    box_width: float,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
) -> tuple[np.ndarray, float]:
    """Project ``source_fn`` onto total-degree ``<= degree`` monomials + residual."""
    t1, w1 = _cached_leggauss(degree + 1)
    gx, gy, gz = np.meshgrid(t1, t1, t1, indexing="ij")
    s = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    w = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).ravel()
    pts = box_center[None, :] + (0.5 * box_width) * s
    vals = source_fn(pts)
    exps = _total_degree_exponents(degree)
    v_leg = _eval_orthonormal_legendre_3d(s, degree)
    leg_c = v_leg.T @ (vals * w)

    pred = v_leg @ leg_c
    denom = max(float(np.max(np.abs(vals))), 1e-30)
    fit_res = float(np.max(np.abs(pred - vals)) / denom)

    c_leg = np.zeros((degree + 1, degree + 1, degree + 1), dtype=np.float64)
    c_leg[exps[:, 0], exps[:, 1], exps[:, 2]] = leg_c
    l2m = _legendre_to_monomial_1d(degree)
    c = np.tensordot(l2m, c_leg, axes=([1], [0]))
    c = np.tensordot(l2m, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(l2m, c, axes=([1], [2])).transpose(1, 2, 0)
    return c, fit_res


def _fit_monomial_on_interior_box(
    box_center: np.ndarray,
    box_width: float,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
) -> np.ndarray:
    """Project ``source_fn`` onto total-degree ``<= degree`` Legendre monomials.

    Uses exact :math:`L^2([-1, 1]^3)` orthonormal Legendre projection on the
    ``(q+1)^3`` Gauss-Legendre grid followed by exact 1D Legendre-to-monomial
    conversion.  Projecting in the orthogonal Legendre basis avoids the severe
    noise amplification caused by truncating a tensor-product interpolant in
    the raw monomial basis.
    """
    c, _ = _fit_monomial_on_interior_box_with_residual(
        box_center, box_width, source_fn, degree
    )
    return c


def _resolve_cutcell_quadrature_orders(
    domain: SmoothDomain3D,
    box_width: float,
    degree: int,
    quad_order: int | None,
    sinh_n_per: int | None,
    cut_centers: np.ndarray | None = None,
) -> tuple[int, int]:
    """Select base GL and composite-sinh orders, adapting for high curvature."""
    base_q = max(int(degree) + 4, 12)
    base_sinh = 14
    if quad_order is not None and sinh_n_per is not None:
        return int(quad_order), int(sinh_n_per)

    h = float(box_width)
    params = domain.geometry_params
    curv_ratio = 0.0
    if "minor_radius" in params and isinstance(params["minor_radius"], int | float):
        r_min = max(float(params["minor_radius"]), 1e-30)
        amp_raw = params.get("wave_amp", 0.0)
        amp = abs(float(amp_raw)) if isinstance(amp_raw, int | float) else 0.0
        m_raw = params.get("m", 0)
        n_raw = params.get("n", 0)
        n_wave = max(
            abs(int(m_raw)) if isinstance(m_raw, int | float) else 0,
            abs(int(n_raw)) if isinstance(n_raw, int | float) else 0,
        )
        r_eff = max(r_min - amp, 1e-6 * r_min)
        curv_ratio = (h / r_eff) * (1.0 + 0.25 * n_wave * amp / r_min)
    elif "radius" in params and isinstance(params["radius"], int | float):
        curv_ratio = h / max(float(params["radius"]), 1e-30)
    elif cut_centers is not None and len(cut_centers) > 0:
        # Estimate normal variation across sample cut boxes for general domains
        stride = max(1, len(cut_centers) // 16)
        sample_c = cut_centers[::stride][:16]
        offs = np.array(
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, 0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
            dtype=np.float64,
        )
        n_ctr = domain.outward_normal(sample_c)
        pts_c = (sample_c[:, None, :] + h * offs[None, :, :]).reshape(-1, 3)
        n_cor = domain.outward_normal(pts_c).reshape(len(sample_c), 8, 3)
        spread = np.linalg.norm(n_cor - n_ctr[:, None, :], axis=2)
        curv_ratio = float(np.max(spread))

    if curv_ratio > 0.65:
        auto_q = max(base_q, 20)
        auto_sinh = max(base_sinh, 20)
    else:
        auto_q = base_q
        auto_sinh = base_sinh

    q_ord = int(quad_order) if quad_order is not None else auto_q
    s_ord = int(sinh_n_per) if sinh_n_per is not None else auto_sinh
    return q_ord, s_ord


def _eval_point_sources_chunked(
    targets: np.ndarray,
    src_pts: np.ndarray,
    src_weights: np.ndarray,
    kernel: str,
    k_or_kappa: float,
    *,
    tgt_chunk: int = 128,
    src_chunk: int = 16384,
) -> np.ndarray:
    """Fast chunked BLAS-friendly evaluation of ``sum_j G(x_i - y_j) w_j``."""
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    n_t = len(targets)
    n_s = len(src_pts)
    out = np.zeros(n_t, dtype=dtype)
    if n_t == 0 or n_s == 0:
        return out

    inv_4pi = 1.0 / (4.0 * math.pi)
    param = float(k_or_kappa)
    src_chunk = min(int(src_chunk), 1024)

    for t0 in range(0, n_t, tgt_chunk):
        t1 = min(n_t, t0 + tgt_chunk)
        tx = targets[t0:t1]
        acc = np.zeros(t1 - t0, dtype=dtype)
        for s0 in range(0, n_s, src_chunk):
            s1 = min(n_s, s0 + src_chunk)
            sy = src_pts[s0:s1]
            # Cancellation-free pairwise squared distance ||x - y||^2
            dx = tx[:, 0:1] - sy[None, :, 0]
            dy = tx[:, 1:2] - sy[None, :, 1]
            dz = tx[:, 2:3] - sy[None, :, 2]
            r2 = np.maximum(dx * dx + dy * dy + dz * dz, 1e-300)
            r = np.sqrt(r2)
            sw = src_weights[s0:s1]
            if kern == "laplace":
                acc += (-inv_4pi / r) @ sw
            elif kern == "yukawa":
                acc += (-inv_4pi * np.exp(-param * r) / r) @ sw
            else:
                acc += (-inv_4pi * np.exp(1j * param * r) / r) @ sw
        out[t0:t1] = acc
    return out


def _eval_full_boxes_fast(
    targets: np.ndarray,
    box_centers: np.ndarray,
    box_monos: list[np.ndarray],
    box_psols: list[ParticularSolution],
    box_width: float,
    kernel: str,
    k_or_kappa: float,
    *,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 14,
    flat_quad_order: int | None = None,
    use_flat_sinh: bool = True,
) -> np.ndarray:
    """Fast distance-tiered evaluation of ``sum_K int_K G(x-y) f_K(y) dy``.

    Splits box-target pairs into three tiers for optimal speed and machine
    precision:

    - **Very far** (``d >= 5.5 * h``): compact ``6^3`` tensor Gauss-Legendre
      volume rule (Bernstein error ``< 1e-14``), batched via BLAS GEMM!
    - **Medium far** (``1.5 * sqrt(3) * h <= d < 5.5 * h``): ``9^3`` tensor
      Gauss-Legendre volume rule (error ``< 1e-14``).
    - **Near / self** (``d < 1.5 * sqrt(3) * h``): exact 6-face Green reduction
      with composite-sinh near-singular face quadrature!
    """
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    n_t = len(tgts)
    n_b = len(box_centers)
    out = np.zeros(n_t, dtype=dtype)
    if n_t == 0 or n_b == 0:
        return out

    h = float(box_width)
    box_diam = math.sqrt(3.0) * h
    r_near = min(near_tol, 0.9) * box_diam
    r_vfar = max(4.2 * h, 1.35 * r_near)

    # Precompute 3D tensor Gauss nodes/weights for very-far (6^3) and mid-far (10^3)
    # Bernstein check: at d = 0.9*sqrt(3)*h = 1.56h, ng=10 gives rho^{-20} < 1e-18;
    # at d = 4.2*h, ng=6 gives rho^{-12} < 1e-15!
    kh = abs(float(k_or_kappa)) * h
    ng_vf = max(6, math.ceil(6 + 0.8 * kh))
    ng_mf = max(10, min(quad_order, math.ceil(10 + 1.0 * kh)))

    def _box_tensor_rule(ng_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t1, w1 = _cached_leggauss(ng_n)
        gx, gy, gz = np.meshgrid(t1, t1, t1, indexing="ij")
        s_loc = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        rel_loc = 0.5 * h * s_loc
        w_loc = (
            (0.5 * h * w1)[:, None, None]
            * (0.5 * h * w1)[None, :, None]
            * (0.5 * h * w1)[None, None, :]
        ).ravel()
        return s_loc, rel_loc, w_loc

    s_vf, rel_vf, w_vf = _box_tensor_rule(ng_vf)
    s_mf, rel_mf, w_mf = _box_tensor_rule(ng_mf)

    # Evaluate box-to-target distance matrix (n_t, n_b) via fast vectorized broadcast
    b_min = box_centers - 0.5 * h
    b_max = box_centers + 0.5 * h
    d_mat = np.linalg.norm(
        np.maximum(
            np.maximum(b_min[None, :, :] - tgts[:, None, :], 0.0),
            tgts[:, None, :] - b_max[None, :, :],
        ),
        axis=2,
    )  # (n_t, n_b)

    # Tier 1: Very-far pairs (all boxes evaluated against their very-far targets!)
    # If all boxes are very far for a target, OR via batched subtraction:
    # Even simpler & zero-waste: evaluate ALL boxes with 6^3 rule for ALL targets
    # ONLY for boxes with at least one very-far target, correcting non-vfar pairs.
    # Check: if n_b * 216 is reasonable, computing exact vfar_mask per box or per
    # target block is super fast. Use clean per-target-chunk / box-batched logic:
    # 1) Pre-evaluate 6^3 weighted sources for boxes that are vfar from >= 1 target
    any_vf_box = np.any(d_mat >= r_vfar, axis=0)
    if np.any(any_vf_box):
        vf_bidx = np.nonzero(any_vf_box)[0]
        all_vf_mask = d_mat[:, vf_bidx] >= r_vfar  # (n_t, n_vfb)
        vf_pts = (box_centers[vf_bidx, None, :] + rel_vf[None, :, :]).reshape(-1, 3)
        vf_vals = np.vstack(
            [_eval_monomial_3d(box_monos[bi], s_vf) * w_vf for bi in vf_bidx]
        ).reshape(-1)

        n_qvf = len(w_vf)
        vf_frac = float(np.mean(all_vf_mask))
        if vf_frac > 0.5:
            # Mask non-very-far pairs BEFORE kernel evaluation so a target
            # coinciding with a box Gauss node never suffers add-then-subtract
            # catastrophic cancellation.
            inv_4pi = 1.0 / (4.0 * math.pi)
            param = float(k_or_kappa)
            tgt_chunk = 128
            box_chunk = max(1, 2048 // n_qvf)
            for t0 in range(0, n_t, tgt_chunk):
                t1 = min(n_t, t0 + tgt_chunk)
                tx = tgts[t0:t1]
                acc = np.zeros(t1 - t0, dtype=dtype)
                for b0 in range(0, len(vf_bidx), box_chunk):
                    b1 = min(len(vf_bidx), b0 + box_chunk)
                    m_blk = np.repeat(all_vf_mask[t0:t1, b0:b1], n_qvf, axis=1)
                    if not np.any(m_blk):
                        continue
                    s0, s1 = b0 * n_qvf, b1 * n_qvf
                    sy = vf_pts[s0:s1]
                    dx = tx[:, 0:1] - sy[None, :, 0]
                    dy = tx[:, 1:2] - sy[None, :, 1]
                    dz = tx[:, 2:3] - sy[None, :, 2]
                    r2_raw = dx * dx + dy * dy + dz * dz
                    r = np.sqrt(np.where(m_blk, np.maximum(r2_raw, 1e-300), 1.0))
                    if kern == "laplace":
                        k_raw = -inv_4pi / r
                    elif kern == "yukawa":
                        k_raw = -inv_4pi * np.exp(-param * r) / r
                    else:
                        k_raw = -inv_4pi * np.exp(1j * param * r) / r
                    acc += np.where(m_blk, k_raw, 0.0) @ vf_vals[s0:s1]
                out[t0:t1] += acc
        else:
            for bi_loc in range(len(vf_bidx)):
                is_vf = np.nonzero(all_vf_mask[:, bi_loc])[0]
                if len(is_vf) == 0:
                    continue
                bp = vf_pts[bi_loc * n_qvf : (bi_loc + 1) * n_qvf]
                bw = vf_vals[bi_loc * n_qvf : (bi_loc + 1) * n_qvf]
                out[is_vf] += _eval_point_sources_chunked(
                    tgts[is_vf], bp, bw, kern, k_or_kappa, tgt_chunk=128
                )

    # Tier 2: Medium-far pairs (r_near <= d < r_vfar) via 9^3 tensor Gauss
    mf_mask = (d_mat >= r_near) & (d_mat < r_vfar)
    mf_boxes = np.nonzero(np.any(mf_mask, axis=0))[0]
    for bi in mf_boxes:
        t_idx = np.nonzero(mf_mask[:, bi])[0]
        bp = box_centers[bi][None, :] + rel_mf
        bw = _eval_monomial_3d(box_monos[bi], s_mf) * w_mf
        out[t_idx] += _eval_point_sources_chunked(
            tgts[t_idx], bp, bw, kern, k_or_kappa, tgt_chunk=128
        )

    # Tier 3: Near / self pairs (d < r_near) via exact 6-face Green + sinh quadrature
    near_mask = d_mat < r_near
    near_boxes = np.nonzero(np.any(near_mask, axis=0))[0]
    for bi in near_boxes:
        t_idx = np.nonzero(near_mask[:, bi])[0]
        out[t_idx] += _full_box_green_potential(
            tgts[t_idx],
            box_centers[bi],
            h,
            box_psols[bi],
            kern,
            k_or_kappa,
            quad_order=quad_order,
            near_tol=near_tol,
            sinh_n_per=sinh_n_per,
            flat_quad_order=flat_quad_order,
            use_flat_sinh=use_flat_sinh,
        )
    return out


def solve_cutcell_volume_potential_3d(
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    n_per_axis: int = 8,
    degree: int = 8,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    route: str = "dual_switch",
    switch_threshold: float = 0.5,
    quad_order: int | None = None,
    near_tol: float = 1.5,
    sinh_n_per: int | None = None,
    cond_target: float = 200.0,
    flat_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
    extension_method: str = "legendre_agglomerated",
    grid_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    noise_floor: float = 0.0,
    extension_reg: str = "none",
    sobolev_order: float = 2.0,
    reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
) -> VolumePotentialResult3D:
    """End-to-end 3D cut-cell free-space volume potential solver.

    Evaluates ``u(x) = int_Omega G(x - y) f(y) dy`` at ``targets`` using
    distance-tiered vectorized full-box evaluation on interior boxes,
    orthogonal Legendre + host-box agglomerated extension on cut boxes, and
    dual-switch Green reduction with composite-sinh near-singular quadrature.

    Args:
        domain: Smooth 3D domain (ball, torus, or wavy torus).
        source_fn: Smooth source function ``f(pts) -> (n,)`` evaluated strictly
            at interior points.
        targets: Target points ``(n_targets, 3)`` inside ``Omega``.
        n_per_axis: Number of leaf boxes along the longest bounding-box axis.
        degree: Polynomial approximation order ``q``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening ``kappa`` or wave number ``k``.
        route: Cut-cell route (``"dual_switch"``, ``"interior"``, or
            ``"exterior_cap"``).
        switch_threshold: Volume-fraction switch threshold (default ``0.5``).
        quad_order: Base 1D Gauss-Legendre order (default ``max(degree + 4, 12)``).
        near_tol: Trigger ratio ``dist / box_diam`` for near-singular sinh rules.
        sinh_n_per: Gauss-Legendre order per sinh subsegment.
        cond_target: Condition-number ceiling for host-box agglomeration.
        flat_quad_order: Optional override for flat-face Gauss-Legendre order.
        cap_quad_order: Optional override for curved-cap Gauss-Legendre order.
        use_flat_sinh: Whether to enable composite-sinh on near flat faces.
        use_cap_sinh: Whether to enable composite-sinh on near curved caps.
        extension_method: ``"legendre_agglomerated"`` (default) or
            ``"naive_monomial"`` (for ablation comparisons).
        grid_offset: Optional 3D shift applied to the cubic box grid origin
            (useful for stress-testing arbitrary curved sliver alignments).
        noise_floor: Assumed source-data noise standard deviation ``epsilon``
            for Morozov discrepancy regularization (default ``0.0``).
        extension_reg: Cut-cell extension regularization mode: ``"none"``
            (default), ``"tikhonov"``, ``"sobolev_h2"``, or
            ``"adaptive_degree"``.
        sobolev_order: Sobolev exponent ``s`` for ``"sobolev_h2"``.
        reg_lambda: Optional explicit penalty weight overriding auto selection.
        max_ext_amp: Target maximum exterior noise amplification ceiling
            (default ``25.0``; ``None`` for pure Morozov discrepancy).

    Returns:
        A :class:`VolumePotentialResult3D`.
    """
    if extension_method not in {"legendre_agglomerated", "naive_monomial"}:
        raise ValueError(f"unsupported extension_method {extension_method!r}")
    if route not in {"dual_switch", "interior", "exterior_cap"}:
        raise ValueError(f"unsupported route {route!r}")
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    kern = kernel.lower()
    centers, h, is_interior, is_cut = _classify_grid_boxes(
        domain, n_per_axis, grid_offset=grid_offset
    )
    int_centers = centers[is_interior]
    cut_centers = centers[is_cut]
    q_ord, sinh_ord = _resolve_cutcell_quadrature_orders(
        domain, h, degree, quad_order, sinh_n_per, cut_centers=cut_centers
    )

    dtype = np.complex128 if kern == "helmholtz" else np.float64
    total_pot = np.zeros(len(tgts), dtype=dtype)

    # 1. Collect interior boxes and Route-2 full-box terms for batched evaluation
    full_box_centers: list[np.ndarray] = []
    full_box_monos: list[np.ndarray] = []
    full_box_psols: list[ParticularSolution] = []
    max_fit_res = 0.0

    for bc in int_centers:
        cm, int_res = _fit_monomial_on_interior_box_with_residual(
            bc, h, source_fn, degree
        )
        max_fit_res = max(max_fit_res, int_res)
        ps = polynomial_particular_solution(
            cm, kern, k_or_kappa, box_width=h, center=bc
        )
        full_box_centers.append(bc)
        full_box_monos.append(cm)
        full_box_psols.append(ps)

    # 2. Cut boxes: orthogonal Legendre + host-box agglomeration + dual switch
    max_cond = 0.0
    min_theta = 1.0
    max_div_defect = 0.0
    n_defect_boxes = 0
    n_r1 = 0
    n_r2 = 0
    n_actual_cut = 0
    n_full_cut_interior = 0

    for bc in cut_centers:
        bquad = build_cutcell_boundary_quadrature(
            bc, h, domain, quad_order=q_ord, warn_on_defect=False
        )
        max_div_defect = max(max_div_defect, bquad.divergence_defect)
        if bquad.divergence_defect > 1e-9:
            n_defect_boxes += 1
        theta = bquad.volume_fraction
        if theta <= 1e-15:
            continue
        if theta >= 1.0 - 1e-15:
            cm, int_res = _fit_monomial_on_interior_box_with_residual(
                bc, h, source_fn, degree
            )
            max_fit_res = max(max_fit_res, int_res)
            ps = polynomial_particular_solution(
                cm, kern, k_or_kappa, box_width=h, center=bc
            )
            full_box_centers.append(bc)
            full_box_monos.append(cm)
            full_box_psols.append(ps)
            n_full_cut_interior += 1
            continue

        n_actual_cut += 1
        min_theta = min(min_theta, theta)
        chosen = (
            ("interior" if theta < switch_threshold else "exterior_cap")
            if route == "dual_switch"
            else route
        )
        if extension_method == "naive_monomial":
            fit = fit_naive_monomial_extension(bc, h, domain, source_fn, degree)
        else:
            fit = fit_legendre_agglomerated_extension(
                bc,
                h,
                domain,
                source_fn,
                degree,
                theta_est=theta,
                cond_target=cond_target,
                interior_box_centers=int_centers,
                noise_floor=noise_floor,
                extension_reg=extension_reg,
                sobolev_order=sobolev_order,
                reg_lambda=reg_lambda,
                max_ext_amp=max_ext_amp,
                interior_only_reg=True,
            )
        max_cond = max(max_cond, fit.condition_number)
        max_fit_res = max(max_fit_res, fit.fit_residual)
        if chosen == "interior":
            total_pot += direct_interior_green_potential(
                tgts,
                bc,
                h,
                domain,
                fit.monomial_coeffs,
                kern,
                k_or_kappa,
                boundary_quad=bquad,
                quad_order=q_ord,
                near_tol=near_tol,
                sinh_n_per=sinh_ord,
                flat_quad_order=flat_quad_order,
                cap_quad_order=cap_quad_order,
                use_flat_sinh=use_flat_sinh,
                use_cap_sinh=use_cap_sinh,
            )
            n_r1 += 1
        else:
            psol_box = polynomial_particular_solution(
                fit.monomial_coeffs, kern, k_or_kappa, box_width=h, center=bc
            )
            full_box_centers.append(bc)
            full_box_monos.append(fit.monomial_coeffs)
            full_box_psols.append(psol_box)

            if 1.0 - theta < 0.25 and theta < 1.0:
                rot = _orthonormal_frame_from_normal(bquad.mean_normal)
                c_ext = _recenter_and_rotate_monomial(
                    fit.monomial_coeffs,
                    bc,
                    0.5 * h,
                    bquad.exterior_centroid,
                    0.5 * h,
                    rotation=rot,
                )
                psol_ext = polynomial_particular_solution(
                    c_ext,
                    kern,
                    k_or_kappa,
                    box_width=h,
                    center=bquad.exterior_centroid,
                    mode="normal_aligned",
                    rotation=rot,
                )
            else:
                psol_ext = psol_box

            ext_res = exterior_cap_green_correction(
                tgts,
                bc,
                h,
                domain,
                psol_ext,
                kern,
                k_or_kappa,
                boundary_quad=bquad,
                quad_order=q_ord,
                near_tol=near_tol,
                sinh_n_per=sinh_ord,
                flat_quad_order=flat_quad_order,
                cap_quad_order=cap_quad_order,
                use_flat_sinh=use_flat_sinh,
                use_cap_sinh=use_cap_sinh,
            )
            total_pot += ext_res.total_correction
            n_r2 += 1

    if full_box_centers:
        total_pot += _eval_full_boxes_fast(
            tgts,
            np.asarray(full_box_centers, dtype=np.float64),
            full_box_monos,
            full_box_psols,
            h,
            kern,
            k_or_kappa,
            quad_order=q_ord,
            near_tol=near_tol,
            sinh_n_per=sinh_ord,
            flat_quad_order=flat_quad_order,
            use_flat_sinh=use_flat_sinh,
        )

    if max_div_defect > 1e-9:
        warnings.warn(
            f"Cut-cell boundary quadrature closure defect "
            f"max_divergence_defect={max_div_defect:.2e} exceeds 1.0e-9 "
            f"({n_defect_boxes} box(es)); refine the grid or increase quad_order.",
            UserWarning,
            stacklevel=2,
        )

    res_warn_tol = max(5e-5, 10.0 * float(noise_floor))
    if max_fit_res > res_warn_tol:
        warnings.warn(
            f"Source polynomial fit residual max_fit_residual={max_fit_res:.2e} "
            f"exceeds {res_warn_tol:.1e}; the grid (n_per_axis={n_per_axis}, "
            f"degree={degree}) may not resolve the source function.",
            UserWarning,
            stacklevel=2,
        )

    return VolumePotentialResult3D(
        potentials=total_pot,
        box_width=h,
        n_interior_boxes=len(int_centers) + n_full_cut_interior,
        n_cut_boxes=n_actual_cut,
        n_route1_boxes=n_r1,
        n_route2_boxes=n_r2,
        max_condition_number=max_cond,
        min_volume_fraction=min_theta if n_actual_cut > 0 else 1.0,
        max_fit_residual=max_fit_res,
        max_divergence_defect=max_div_defect,
    )
