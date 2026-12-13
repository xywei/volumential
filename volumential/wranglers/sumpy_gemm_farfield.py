# SPDX-License-Identifier: MIT
"""Zero-codegen algebraic BLAS/SciPy CPU far-field engine for the Sumpy backend.

On CPU OpenCL devices (e.g. PoCL), Sumpy's symbolic VolumeTaylor codegen
unrolls :math:`O(p^3)` symbolic derivatives and falls back to an uncached Loopy
FFT inside M2L. For ``VolumeTaylor`` and ``LinearPDEConformingVolumeTaylor``
expansions, all five FMM stages reduce to exact algebraic operations:

- **P2M / L2P**: one BLAS Level-3 GEMM per level using exact numerical Taylor
  monomials projected through Sumpy's own ``LinearPDEBasedExpansionTermsWrangler``.
- **M2M / L2L**: :math:`2^d` BLAS Level-3 GEMMs per level (one per child octant)
  using separable 1D binomial shifts — eliminating Sumpy's multi-second M2M codegen.
- **M2L**: pure-NumPy preprocess/postprocess, multi-threaded ``scipy.fft``
  (replacing the uncached Loopy fallback FFT), and class-grouped accumulation.

Every stage falls back automatically to ``SumpyExpansionWrangler`` on GPUs, for
custom/unsupported expansions, or when ``VOLUMENTIAL_SUMPY_CPU_FAST=0`` is set.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from pytools.obj_array import new_1d as obj_array_1d

from volumential.wranglers.box_layout import _array_layout_cache_token


_OFFSET_RTOL = 1.0e-12
_FALSE_ENV = frozenset({"0", "false", "no", "off"})


def _cpu_fast_enabled(wrangler) -> bool:
    """Whether *wrangler* runs on a CPU OpenCL device with fast CPU far-field enabled."""
    flag = os.environ.get("VOLUMENTIAL_SUMPY_CPU_FAST", "").strip().lower()
    if flag in _FALSE_ENV:
        return False
    device = getattr(wrangler.queue, "device", None)
    return device is not None and bool(device.type & cl.device_type.CPU)


def _cpu_gemm_eligible(wrangler) -> bool:
    """Whether *wrangler* runs on a CPU OpenCL device with no per-source extras."""
    if not _cpu_fast_enabled(wrangler):
        return False
    if getattr(wrangler, "source_extra_kwargs", None):
        return False
    return True


def _eval_sym_coeff(expr: Any, subs_map: dict[str, Any]) -> complex:
    """Evaluate a small symbolic PDE or kernel coefficient numerically."""
    if isinstance(expr, (int, float, complex, np.number)):
        return complex(expr)

    from pymbolic import evaluate as pymbolic_evaluate
    from pymbolic.primitives import ExpressionNode

    if isinstance(expr, ExpressionNode):
        ctx: dict[str, Any] = {"pi": math.pi, "I": 1j}
        if subs_map:
            ctx.update(subs_map)
            for k, v in subs_map.items():
                ctx.setdefault(f"_spatial_constant_{k}", v)
        return complex(pymbolic_evaluate(expr, ctx))

    if not getattr(expr, "free_symbols", None):
        try:
            return complex(expr)
        except (TypeError, RuntimeError):
            pass

    subbed = expr
    if subs_map and hasattr(expr, "subs"):
        sym_subs: dict[Any, Any] = {}
        free_syms = getattr(expr, "free_symbols", None)
        if free_syms:
            for s in free_syms:
                name = getattr(s, "name", str(s))
                if name in subs_map:
                    sym_subs[s] = subs_map[name]
                elif name.startswith("_spatial_constant_") and name[18:] in subs_map:
                    sym_subs[s] = subs_map[name[18:]]
        if not sym_subs:
            import sumpy.symbolic as sym

            for k, v in subs_map.items():
                sym_subs[sym.Symbol(k)] = v
                sym_subs[sym.Symbol(f"_spatial_constant_{k}")] = v
        subbed = expr.subs(sym_subs)
    try:
        return complex(subbed)
    except (TypeError, RuntimeError):
        return complex(subbed.evalf() if hasattr(subbed, "evalf") else subbed.n())


def _numeric_projection_matrix(
    expn,
    rscale: float,
    kernel_extra_kwargs: dict[str, Any],
    dtype: np.dtype,
) -> np.ndarray | None:
    """Build exact ``(n_full, n_stored)`` projection matrix ``P`` for *expn*.

    Satisfies ``c_local_full = P @ c_local_stored`` and
    ``c_mpole_stored = P.T @ c_mpole_full``. Returns ``None`` if *expn* is not
    a supported VolumeTaylor expansion or symbolic coefficients cannot be
    evaluated numerically.
    """
    from sumpy.expansion import (
        LinearPDEBasedExpansionTermsWrangler,
        VolumeTaylorExpansionMixin,
    )

    if not isinstance(expn, VolumeTaylorExpansionMixin):
        return None

    full_mis = list(expn.get_full_coefficient_identifiers())
    stored_mis = list(expn.get_coefficient_identifiers())
    n_full = len(full_mis)
    n_stored = len(stored_mis)
    rscale_eff = float(rscale) if getattr(expn, "use_rscale", True) else 1.0
    dtype = np.dtype(dtype)
    is_complex = np.issubdtype(dtype, np.complexfloating)

    wrangler = expn.expansion_terms_wrangler
    if not isinstance(wrangler, LinearPDEBasedExpansionTermsWrangler):
        if full_mis == stored_mis:
            return np.eye(n_full, dtype=dtype)
        return None

    _, op = wrangler.get_stored_ids_and_unscaled_projection_matrix()
    subs_map = dict(kernel_extra_kwargs or {})
    coeff_cache: dict[Any, complex] = {}

    def _val(sym_c: Any) -> complex:
        if sym_c not in coeff_cache:
            coeff_cache[sym_c] = _eval_sym_coeff(sym_c, subs_map)
        return coeff_cache[sym_c]

    P = np.zeros((n_full, n_stored), dtype=np.complex128 if is_complex else np.float64)
    full_degs = [sum(mi) for mi in full_mis]
    try:
        for row in range(n_full):
            for col, c in op.from_input_coeffs_by_row[row]:
                v = _val(c)
                if not is_complex and abs(v.imag) > 1e-14 * max(1.0, abs(v.real)):
                    return None
                P[row, col] += v if is_complex else v.real
            row_deg = full_degs[row]
            for prev_row, c in op.from_output_coeffs_by_row[row]:
                v = _val(c) * (rscale_eff ** (row_deg - full_degs[prev_row]))
                if not is_complex and abs(v.imag) > 1e-14 * max(1.0, abs(v.real)):
                    return None
                P[row] += (v if is_complex else v.real) * P[prev_row]
    except Exception:
        return None

    return np.ascontiguousarray(P, dtype=dtype)


def _cached_projection_matrix(wrangler, expn, rscale: float) -> np.ndarray | None:
    """Memoize ``_numeric_projection_matrix`` on *wrangler*."""
    cache = getattr(wrangler, "_sumpy_proj_mat_cache", None)
    if cache is None:
        cache = {}
        wrangler._sumpy_proj_mat_cache = cache
    k_items = tuple(sorted((k, repr(v)) for k, v in (wrangler.kernel_extra_kwargs or {}).items()))
    key = (type(expn), expn.kernel, expn.order, getattr(expn, "use_rscale", True), float(rscale), k_items, np.dtype(wrangler.dtype))
    if key not in cache:
        cache[key] = _numeric_projection_matrix(
            expn, float(rscale), wrangler.kernel_extra_kwargs, wrangler.dtype
        )
    return cache[key]


@lru_cache(maxsize=64)
def _factorials_table(max_deg: int) -> np.ndarray:
    """Array ``[0!, 1!, ..., max_deg!]`` as ``float64``."""
    return np.array([float(math.factorial(k)) for k in range(max_deg + 1)], dtype=np.float64)


def _monomial_matrix(
    offsets: np.ndarray,
    mis: list[tuple[int, ...]],
    rscale: float,
    dtype: np.dtype,
    deriv_mi: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Build ``(n_pts, len(mis))`` matrix of ``(offsets / rscale)**mi / mi!``.

    When *deriv_mi* is given, differentiates each monomial with respect to
    ``offsets`` by multi-index *deriv_mi* (for ``AxisTargetDerivative`` L2P).
    """
    dim, n_pts = offsets.shape
    max_deg = max((max(mi) for mi in mis), default=0)
    inv_fact = 1.0 / _factorials_table(max_deg)
    scaled = np.asarray(offsets, dtype=np.float64) / float(rscale)

    # Precompute 1D powers: powers[ax, deg, pt] = scaled[ax, pt]**deg / deg!
    powers = np.ones((dim, max_deg + 1, n_pts), dtype=np.float64)
    for ax in range(dim):
        for deg in range(1, max_deg + 1):
            powers[ax, deg] = powers[ax, deg - 1] * scaled[ax]
    powers *= inv_fact[None, :, None]

    n_mis = len(mis)
    out = np.zeros((n_pts, n_mis), dtype=np.float64)
    if deriv_mi is None:
        mi_arr = np.asarray(mis, dtype=np.intp)
        prod = np.ones((n_mis, n_pts), dtype=np.float64)
        for ax in range(dim):
            prod *= powers[ax, mi_arr[:, ax]]
        out[:] = prod.T
    else:
        d_order = sum(deriv_mi)
        inv_rscale_pow = float(rscale) ** (-d_order)
        for col, mi in enumerate(mis):
            rem = tuple(mi[ax] - deriv_mi[ax] for ax in range(dim))
            if any(r < 0 for r in rem):
                continue
            val = np.full(n_pts, inv_rscale_pow, dtype=np.float64)
            for ax in range(dim):
                val *= powers[ax, rem[ax]]
            out[:, col] = val

    return np.ascontiguousarray(out, dtype=dtype)


def _parse_axis_target_derivative(kernel) -> tuple[Any, tuple[int, ...]] | None:
    """Unwrap nested ``AxisTargetDerivative`` wrappers into ``(base_kernel, deriv_mi)``."""
    from sumpy.kernel import AxisTargetDerivative, KernelWrapper

    deriv_counts = [0] * kernel.dim
    cur = kernel
    while isinstance(cur, AxisTargetDerivative):
        deriv_counts[cur.axis] += 1
        cur = cur.inner_kernel
    if isinstance(cur, KernelWrapper):
        return None
    return cur, tuple(deriv_counts)


def _check_level_layout(
    tree_centers: np.ndarray,
    points_host: np.ndarray,
    box_starts: np.ndarray,
    box_counts: np.ndarray,
    boxes: np.ndarray,
    root_extent: float,
    lev: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Verify uniform relative node layout across *boxes* on level *lev*.

    :returns: ``(nonempty_boxes, ref_offsets, gather_idx)`` or ``None`` if boxes
        do not share a common relative node layout.
    """
    counts = box_counts[boxes]
    nonempty = counts > 0
    boxes_ne = boxes[nonempty]
    if len(boxes_ne) == 0:
        return boxes_ne, np.empty((tree_centers.shape[0], 0)), np.empty((0, 0), dtype=np.int64)
    counts_ne = counts[nonempty]
    n_pts = int(counts_ne[0])
    if not np.all(counts_ne == n_pts):
        return None

    starts_ne = box_starts[boxes_ne].astype(np.int64)
    gather_idx = starts_ne[:, None] + np.arange(n_pts, dtype=np.int64)[None, :]
    offsets = points_host[:, gather_idx] - tree_centers[:, boxes_ne][:, :, None]
    ref_offsets = np.ascontiguousarray(offsets[:, 0, :])
    tol = _OFFSET_RTOL * float(root_extent) * (0.5**lev)
    if np.max(np.abs(offsets - ref_offsets[:, None, :])) >= tol:
        return None
    return boxes_ne, ref_offsets, np.ascontiguousarray(gather_idx, dtype=np.int64)


def _get_host_tree_geometry(wrangler):
    """Cache host copies of tree centers, sources, targets, starts, counts, and hierarchy."""
    cache = getattr(wrangler, "_sumpy_gemm_tree_geom", None)
    if cache is not None:
        return cache
    q = wrangler.queue
    t = wrangler.tree
    sources_h = np.stack([ax.get(q) for ax in t.sources], axis=0)
    if getattr(t, "sources_are_targets", False):
        targets_h = sources_h
        tgt_starts = t.box_source_starts.get(q)
        tgt_counts = t.box_source_counts_nonchild.get(q)
    else:
        targets_h = np.stack([ax.get(q) for ax in t.targets], axis=0)
        tgt_starts = t.box_target_starts.get(q)
        tgt_counts = t.box_target_counts_nonchild.get(q)
    cache = {
        "centers": t.box_centers.get(q),
        "sources": sources_h,
        "src_starts": t.box_source_starts.get(q),
        "src_counts": t.box_source_counts_nonchild.get(q),
        "targets": targets_h,
        "tgt_starts": tgt_starts,
        "tgt_counts": tgt_counts,
        "box_child_ids": t.box_child_ids.get(q),
        "box_parent_ids": t.box_parent_ids.get(q),
    }
    wrangler._sumpy_gemm_tree_geom = cache
    return cache


def _to_host_array(arr, q) -> np.ndarray:
    """Return *arr* as a NumPy array on host."""
    return arr.get(q) if hasattr(arr, "get") else np.asarray(arr)


def _level_slice_host(
    flat_h: np.ndarray,
    flat_dev: cla.Array,
    view_dev: cla.Array,
) -> np.ndarray:
    """Return a 2D view into *flat_h* matching the device slice *view_dev*."""
    offset_elems = (view_dev.offset - flat_dev.offset) // flat_dev.dtype.itemsize
    n_boxes, n_coefs = view_dev.shape
    return flat_h[offset_elems : offset_elems + n_boxes * n_coefs].reshape(n_boxes, n_coefs)


# {{{ P2M: zero-codegen algebraic BLAS GEMM


def _is_stock_volume_taylor_mpole(expn) -> bool:
    """Return True iff *expn* is a stock Sumpy VolumeTaylor multipole class."""
    from sumpy.expansion.multipole import (
        LinearPDEConformingVolumeTaylorMultipoleExpansion,
        VolumeTaylorMultipoleExpansion,
    )

    return type(expn) in (
        VolumeTaylorMultipoleExpansion,
        LinearPDEConformingVolumeTaylorMultipoleExpansion,
    )


def _is_stock_volume_taylor_local(expn) -> bool:
    """Return True iff *expn* is a stock Sumpy VolumeTaylor local class."""
    from sumpy.expansion.local import (
        LinearPDEConformingVolumeTaylorLocalExpansion,
        VolumeTaylorLocalExpansion,
    )

    return type(expn) in (
        VolumeTaylorLocalExpansion,
        LinearPDEConformingVolumeTaylorLocalExpansion,
    )


def _build_algebraic_p2m_matrix(wrangler, lev: int, ref_offsets: np.ndarray) -> np.ndarray | None:
    """Build ``(n_pts, n_mpole_coefs)`` P2M matrix directly without Sumpy codegen."""
    from sumpy.kernel import KernelWrapper

    order = wrangler.level_orders[lev]
    mpole_expn = wrangler.tree_indep.multipole_expansion(order)
    if not _is_stock_volume_taylor_mpole(mpole_expn):
        return None
    src_kernels = getattr(wrangler.tree_indep, "expansion_source_kernels", None)
    if src_kernels is None or len(src_kernels) != 1 or isinstance(src_kernels[0], KernelWrapper):
        return None

    rscale = float(wrangler.level_to_rscale(lev))
    P = _cached_projection_matrix(wrangler, mpole_expn, rscale)
    if P is None:
        return None

    # Sumpy P2E uses a = center - source = -ref_offsets.
    rscale_eff = rscale if getattr(mpole_expn, "use_rscale", True) else 1.0
    full_mis = list(mpole_expn.get_full_coefficient_identifiers())
    M_full = _monomial_matrix(-ref_offsets, full_mis, rscale_eff, wrangler.dtype)
    return np.ascontiguousarray(M_full @ P)


def _build_sumpy_p2m_matrix(wrangler, lev: int, ref_offsets: np.ndarray) -> np.ndarray:
    """Build the ``(n_pts, n_mpole_coefs)`` P2M matrix via Sumpy's own p2m fallback."""
    actx = wrangler._actx
    q = wrangler.queue
    dim, n_pts = ref_offsets.shape
    order = wrangler.level_orders[lev]
    p2m = wrangler.tree_indep.p2m(order)
    ncoefs = len(wrangler.tree_indep.multipole_expansion(order))

    coord_dtype = wrangler.tree.coord_dtype
    box_id_dtype = wrangler.tree.box_id_dtype
    centers = cla.zeros(q, (dim, n_pts), dtype=coord_dtype)
    sources = obj_array_1d(
        [cla.to_device(q, np.ascontiguousarray(ref_offsets[ax], dtype=coord_dtype)) for ax in range(dim)]
    )
    source_boxes = cla.to_device(q, np.arange(n_pts, dtype=box_id_dtype))
    box_starts = cla.to_device(q, np.arange(n_pts, dtype=box_id_dtype))
    box_counts = cla.to_device(q, np.ones(n_pts, dtype=box_id_dtype))
    strengths = obj_array_1d([cla.to_device(q, np.ones(n_pts, dtype=wrangler.dtype))])
    tgt_exp = cla.zeros(q, (n_pts, ncoefs), dtype=wrangler.dtype)

    kwargs = dict(wrangler.extra_kwargs)
    kwargs.update(
        sources=sources,
        box_source_starts=box_starts,
        box_source_counts_nonchild=box_counts,
    )
    res = p2m(
        actx,
        source_boxes=source_boxes,
        centers=centers,
        strengths=strengths,
        tgt_expansions=tgt_exp,
        tgt_base_ibox=0,
        rscale=wrangler.level_to_rscale(lev),
        **kwargs,
    )
    return np.ascontiguousarray(res.get(q))


def form_multipoles_gemm(
    wrangler, level_start_source_box_nrs, source_boxes, src_weights
):
    """Evaluate Sumpy P2M via one BLAS GEMM per level, or return ``None`` to fall back."""
    if not _cpu_gemm_eligible(wrangler):
        return None
    if len(src_weights) != 1 or wrangler.tree_indep.strength_usage is not None:
        return None

    q = wrangler.queue
    geom = _get_host_tree_geometry(wrangler)
    level_starts = _to_host_array(level_start_source_box_nrs, q)
    sboxes_all = _to_host_array(source_boxes, q)

    plan_cache = getattr(wrangler, "_sumpy_p2m_gemm_cache", None)
    if plan_cache is None:
        plan_cache = {}
        wrangler._sumpy_p2m_gemm_cache = plan_cache

    key = (
        _array_layout_cache_token(level_start_source_box_nrs, q),
        _array_layout_cache_token(source_boxes, q),
    )
    level_plans = plan_cache.get(key)
    if level_plans is None:
        level_plans = []
        for lev in range(wrangler.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            boxes = sboxes_all[start:stop]
            checked = _check_level_layout(
                geom["centers"], geom["sources"],
                geom["src_starts"], geom["src_counts"],
                boxes, wrangler.tree.root_extent, lev,
            )
            if checked is None:
                plan_cache[key] = False
                return None
            boxes_ne, ref_offsets, gather_idx = checked
            if len(boxes_ne) == 0:
                continue
            p2m_mat = _build_algebraic_p2m_matrix(wrangler, lev, ref_offsets)
            if p2m_mat is None:
                p2m_mat = _build_sumpy_p2m_matrix(wrangler, lev, ref_offsets)
            level_plans.append((lev, boxes_ne, gather_idx, p2m_mat))
        plan_cache[key] = level_plans
    elif level_plans is False:
        return None

    weights_h = _to_host_array(src_weights[0], q)
    mpoles = wrangler.multipole_expansion_zeros(wrangler._actx)
    mpoles_h = np.zeros(mpoles.shape, dtype=mpoles.dtype)
    for lev, boxes_ne, gather_idx, p2m_mat in level_plans:
        level_start_ibox, view_dev = wrangler.multipole_expansions_view(mpoles, lev)
        view_h = _level_slice_host(mpoles_h, mpoles, view_dev)
        w_box = np.asarray(weights_h[gather_idx], dtype=p2m_mat.dtype)
        view_h[boxes_ne - level_start_ibox] = w_box @ p2m_mat

    evt = cl.enqueue_copy(q, mpoles.data, mpoles_h)
    mpoles.add_event(evt)
    return mpoles


# }}}


# {{{ M2M & L2L: zero-codegen algebraic octant-batched BLAS GEMM


def _build_m2m_matrix(
    wrangler,
    src_expn,
    tgt_expn,
    src_rscale: float,
    tgt_rscale: float,
    dvec: np.ndarray,
) -> np.ndarray | None:
    """Build exact ``(n_src_stored, n_tgt_stored)`` M2M matrix for shift *dvec*.

    Matches ``VolumeTaylorMultipoleExpansionBase.translate_from`` with
    ``dvec = tgt_center - src_center`` using separable 1D shifts on the
    multi-index tensor grid (zero symbolic codegen).
    """
    if not (
        _is_stock_volume_taylor_mpole(src_expn)
        and _is_stock_volume_taylor_mpole(tgt_expn)
    ):
        return None

    P_tgt = _cached_projection_matrix(wrangler, tgt_expn, tgt_rscale)
    if P_tgt is None:
        return None

    use_rscale = getattr(tgt_expn, "use_rscale", True)
    sr = float(src_rscale) if use_rscale else 1.0
    tr = float(tgt_rscale) if use_rscale else 1.0

    dim = tgt_expn.dim
    p_tgt = int(tgt_expn.order)
    src_mis = list(src_expn.get_coefficient_identifiers())
    tgt_full_mis = list(tgt_expn.get_full_coefficient_identifiers())
    n_src = len(src_mis)
    dtype = np.dtype(wrangler.dtype)

    # Embed src stored basis into dense (n_src, p+1, ..., p+1) tensor scaled by (sr/tr)**|k|
    # Because M2M multiplies c_src[k] by k! * comb(n,k) / n! * (d/tr)**(n-k) * (sr/tr)**|k|
    # = c_src[k] * (sr/tr)**|k| * (d/tr)**(n-k) / (n-k)!
    grid_shape = (n_src,) + (p_tgt + 1,) * dim
    grid = np.zeros(grid_shape, dtype=np.float64)
    ratio = sr / tr
    for idx, mi in enumerate(src_mis):
        if all(m <= p_tgt for m in mi):
            grid[(idx, *mi)] = ratio ** sum(mi)

    # Apply separable 1D lower-triangular shift matrices along each axis
    inv_fact = 1.0 / _factorials_table(p_tgt)
    d_scaled = np.asarray(dvec, dtype=np.float64) / tr
    for ax in range(dim):
        # S[k, n] = (d_a / tr)**(n - k) / (n - k)! for n >= k, else 0
        S = np.zeros((p_tgt + 1, p_tgt + 1), dtype=np.float64)
        da = d_scaled[ax]
        pows = np.array([da**m * inv_fact[m] for m in range(p_tgt + 1)], dtype=np.float64)
        for k in range(p_tgt + 1):
            S[k, k:] = pows[: p_tgt + 1 - k]
        # Contract axis (ax + 1) of grid with axis 0 of S
        grid = np.tensordot(grid, S, axes=([ax + 1], [0]))
        grid = np.moveaxis(grid, -1, ax + 1)

    # Extract tgt_full_mis columns -> (n_src, n_tgt_full), then project via P_tgt
    tgt_idx = tuple(np.array([mi[ax] for mi in tgt_full_mis], dtype=np.intp) for ax in range(dim))
    T_full = np.asarray(grid[(slice(None), *tgt_idx)], dtype=dtype)
    return np.ascontiguousarray(T_full @ P_tgt)


def _build_l2l_matrix(
    wrangler,
    src_expn,
    tgt_expn,
    src_rscale: float,
    tgt_rscale: float,
    dvec: np.ndarray,
) -> np.ndarray | None:
    """Build exact ``(n_src_stored, n_tgt_stored)`` L2L matrix for shift *dvec*.

    Matches ``VolumeTaylorLocalExpansionBase.translate_from`` with
    ``dvec = tgt_center - src_center`` using separable 1D shifts (zero codegen).
    """
    if not (
        _is_stock_volume_taylor_local(src_expn)
        and _is_stock_volume_taylor_local(tgt_expn)
    ):
        return None

    P_src = _cached_projection_matrix(wrangler, src_expn, src_rscale)
    if P_src is None:
        return None

    use_rscale = getattr(tgt_expn, "use_rscale", True)
    sr = float(src_rscale) if use_rscale else 1.0
    tr = float(tgt_rscale) if use_rscale else 1.0

    dim = tgt_expn.dim
    p_src = int(src_expn.order)
    src_full_mis = list(src_expn.get_full_coefficient_identifiers())
    tgt_mis = list(tgt_expn.get_coefficient_identifiers())
    n_src_stored = P_src.shape[1]
    dtype = np.dtype(wrangler.dtype)

    # Place P_src^T (n_src_stored, n_src_full) onto dense (n_src_stored, p_src+1, ..., p_src+1) grid
    grid = np.zeros((n_src_stored,) + (p_src + 1,) * dim, dtype=dtype)
    src_idx = tuple(np.array([mi[ax] for mi in src_full_mis], dtype=np.intp) for ax in range(dim))
    grid[(slice(None), *src_idx)] = P_src.T

    # Separable 1D upper-triangular shift:
    # c_new[m] = sum_{q >= 0, m+q <= p_src} c_old[m + q] * (d_a / sr)**q / q!
    inv_fact = 1.0 / _factorials_table(p_src)
    d_scaled = np.asarray(dvec, dtype=np.float64) / sr
    for ax in range(dim):
        S = np.zeros((p_src + 1, p_src + 1), dtype=np.float64)
        da = d_scaled[ax]
        pows = np.array([da**q * inv_fact[q] for q in range(p_src + 1)], dtype=np.float64)
        for m in range(p_src + 1):
            # S[src_idx=m+q, out_idx=m] = pows[q]
            S[m:, m] = pows[: p_src + 1 - m]
        grid = np.tensordot(grid, S, axes=([ax + 1], [0]))
        grid = np.moveaxis(grid, -1, ax + 1)

    ratio = tr / sr
    out = np.zeros((n_src_stored, len(tgt_mis)), dtype=dtype)
    for col, mi in enumerate(tgt_mis):
        if all(m <= p_src for m in mi):
            out[:, col] = grid[(slice(None), *mi)] * (ratio ** sum(mi))
    return np.ascontiguousarray(out)


def _group_by_displacement(
    dvecs: np.ndarray, tol: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group row indices of ``(dim, N)`` *dvecs* sharing the same displacement vector."""
    n = dvecs.shape[1]
    if n == 0:
        return []
    scale = max(tol, 1e-300)
    keys = np.round(dvecs / scale).astype(np.int64).T
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    groups = []
    for g in range(len(uniq)):
        idx = np.flatnonzero(inv == g)
        ref = np.ascontiguousarray(dvecs[:, idx[0]])
        groups.append((ref, idx))
    return groups


def coarsen_multipoles_gemm(
    wrangler, level_start_source_parent_box_nrs, source_parent_boxes, mpoles
):
    """Evaluate Sumpy M2M via octant-batched BLAS GEMMs, or return ``None`` to fall back."""
    if not _cpu_fast_enabled(wrangler):
        return None

    q = wrangler.queue
    tree = wrangler.tree
    geom = _get_host_tree_geometry(wrangler)
    level_starts = _to_host_array(level_start_source_parent_box_nrs, q)
    parent_boxes_all = _to_host_array(source_parent_boxes, q)

    plan_cache = getattr(wrangler, "_sumpy_m2m_gemm_cache", None)
    if plan_cache is None:
        plan_cache = {}
        wrangler._sumpy_m2m_gemm_cache = plan_cache

    key = (
        _array_layout_cache_token(level_start_source_parent_box_nrs, q),
        _array_layout_cache_token(source_parent_boxes, q),
    )
    level_plans = plan_cache.get(key)
    if level_plans is None:
        level_plans = []
        centers = geom["centers"]
        child_ids = geom["box_child_ids"]
        nchildren = 2**tree.dimensions
        for source_level in range(tree.nlevels - 1, 2, -1):
            target_level = source_level - 1
            start, stop = int(level_starts[target_level]), int(level_starts[target_level + 1])
            if start == stop:
                continue
            src_expn = wrangler.tree_indep.multipole_expansion(wrangler.level_orders[source_level])
            tgt_expn = wrangler.tree_indep.multipole_expansion(wrangler.level_orders[target_level])
            if not (
                _is_stock_volume_taylor_mpole(src_expn)
                and _is_stock_volume_taylor_mpole(tgt_expn)
            ):
                plan_cache[key] = False
                return None

            pboxes = parent_boxes_all[start:stop]
            src_rscale = float(wrangler.level_to_rscale(source_level))
            tgt_rscale = float(wrangler.level_to_rscale(target_level))
            tol = 1e-9 * float(tree.root_extent) * (0.5**source_level)

            slot_ops = []
            for ic in range(nchildren):
                cboxes = child_ids[ic, pboxes]
                valid = cboxes != 0
                if not np.any(valid):
                    continue
                p_valid = pboxes[valid]
                c_valid = cboxes[valid]
                # d = tgt_center - src_center = parent_center - child_center
                dvecs = centers[:, p_valid] - centers[:, c_valid]
                for ref_d, grp_idx in _group_by_displacement(dvecs, tol):
                    mat = _build_m2m_matrix(wrangler, src_expn, tgt_expn, src_rscale, tgt_rscale, ref_d)
                    if mat is None:
                        plan_cache[key] = False
                        return None
                    slot_ops.append((p_valid[grp_idx], c_valid[grp_idx], mat))
            level_plans.append((source_level, target_level, slot_ops))
        plan_cache[key] = level_plans
    elif level_plans is False:
        return None

    if not level_plans:
        return mpoles

    mpoles_h = mpoles.get(q)
    for source_level, target_level, slot_ops in level_plans:
        src_start_ibox, src_view_dev = wrangler.multipole_expansions_view(mpoles, source_level)
        tgt_start_ibox, tgt_view_dev = wrangler.multipole_expansions_view(mpoles, target_level)
        src_view_h = _level_slice_host(mpoles_h, mpoles, src_view_dev)
        tgt_view_h = _level_slice_host(mpoles_h, mpoles, tgt_view_dev)
        for p_boxes, c_boxes, mat in slot_ops:
            tgt_view_h[p_boxes - tgt_start_ibox] += src_view_h[c_boxes - src_start_ibox] @ mat

    evt = cl.enqueue_copy(q, mpoles.data, mpoles_h)
    mpoles.add_event(evt)
    return mpoles


def refine_locals_gemm(
    wrangler, level_start_target_or_target_parent_box_nrs, target_or_target_parent_boxes, local_exps
):
    """Evaluate Sumpy L2L via octant-batched BLAS GEMMs, or return ``None`` to fall back."""
    if not _cpu_fast_enabled(wrangler):
        return None

    q = wrangler.queue
    tree = wrangler.tree
    geom = _get_host_tree_geometry(wrangler)
    level_starts = _to_host_array(level_start_target_or_target_parent_box_nrs, q)
    tboxes_all = _to_host_array(target_or_target_parent_boxes, q)

    plan_cache = getattr(wrangler, "_sumpy_l2l_gemm_cache", None)
    if plan_cache is None:
        plan_cache = {}
        wrangler._sumpy_l2l_gemm_cache = plan_cache

    key = (
        _array_layout_cache_token(level_start_target_or_target_parent_box_nrs, q),
        _array_layout_cache_token(target_or_target_parent_boxes, q),
    )
    level_plans = plan_cache.get(key)
    if level_plans is None:
        level_plans = []
        centers = geom["centers"]
        parent_ids = geom["box_parent_ids"]
        for target_lev in range(1, tree.nlevels):
            source_lev = target_lev - 1
            start, stop = int(level_starts[target_lev]), int(level_starts[target_lev + 1])
            if start == stop:
                continue
            src_expn = wrangler.tree_indep.local_expansion(wrangler.level_orders[source_lev])
            tgt_expn = wrangler.tree_indep.local_expansion(wrangler.level_orders[target_lev])
            if not (
                _is_stock_volume_taylor_local(src_expn)
                and _is_stock_volume_taylor_local(tgt_expn)
            ):
                plan_cache[key] = False
                return None

            tboxes = tboxes_all[start:stop]
            pboxes = parent_ids[tboxes]
            src_rscale = float(wrangler.level_to_rscale(source_lev))
            tgt_rscale = float(wrangler.level_to_rscale(target_lev))
            tol = 1e-9 * float(tree.root_extent) * (0.5**target_lev)
            # d = tgt_center - src_center = child_center - parent_center
            dvecs = centers[:, tboxes] - centers[:, pboxes]

            slot_ops = []
            for ref_d, grp_idx in _group_by_displacement(dvecs, tol):
                mat = _build_l2l_matrix(wrangler, src_expn, tgt_expn, src_rscale, tgt_rscale, ref_d)
                if mat is None:
                    plan_cache[key] = False
                    return None
                slot_ops.append((tboxes[grp_idx], pboxes[grp_idx], mat))
            level_plans.append((source_lev, target_lev, slot_ops))
        plan_cache[key] = level_plans
    elif level_plans is False:
        return None

    if not level_plans:
        return local_exps

    locals_h = local_exps.get(q)
    for source_lev, target_lev, slot_ops in level_plans:
        src_start_ibox, src_view_dev = wrangler.local_expansions_view(local_exps, source_lev)
        tgt_start_ibox, tgt_view_dev = wrangler.local_expansions_view(local_exps, target_lev)
        src_view_h = _level_slice_host(locals_h, local_exps, src_view_dev)
        tgt_view_h = _level_slice_host(locals_h, local_exps, tgt_view_dev)
        for t_boxes, p_boxes, mat in slot_ops:
            tgt_view_h[t_boxes - tgt_start_ibox] += src_view_h[p_boxes - src_start_ibox] @ mat

    evt = cl.enqueue_copy(q, local_exps.data, locals_h)
    local_exps.add_event(evt)
    return local_exps


# }}}


# {{{ L2P: zero-codegen algebraic BLAS GEMM


def _build_algebraic_l2p_matrices(
    wrangler, lev: int, ref_offsets: np.ndarray
) -> list[np.ndarray] | None:
    """Build ``(n_local_coefs, n_pts)`` L2P matrix per target kernel without Sumpy codegen."""
    order = wrangler.level_orders[lev]
    local_expn = wrangler.tree_indep.local_expansion(order)
    if not _is_stock_volume_taylor_local(local_expn):
        return None

    rscale = float(wrangler.level_to_rscale(lev))
    P = _cached_projection_matrix(wrangler, local_expn, rscale)
    if P is None:
        return None

    rscale_eff = rscale if getattr(local_expn, "use_rscale", True) else 1.0
    full_mis = list(local_expn.get_full_coefficient_identifiers())
    subs_map = dict(wrangler.kernel_extra_kwargs or {})
    is_complex = np.issubdtype(np.dtype(wrangler.dtype), np.complexfloating)
    mats = []
    for out_knl in wrangler.tree_indep.target_kernels:
        parsed = _parse_axis_target_derivative(out_knl)
        if parsed is None:
            return None
        base_knl, deriv_mi = parsed
        if base_knl != local_expn.kernel:
            return None
        try:
            gscale = _eval_sym_coeff(out_knl.get_global_scaling_const(), subs_map)
        except Exception:
            return None
        if not is_complex and abs(gscale.imag) > 1e-14 * max(1.0, abs(gscale.real)):
            return None
        scale_val = gscale if is_complex else gscale.real
        # Sumpy E2P uses b = target - center = +ref_offsets and multiplies by
        # out_knl.get_global_scaling_const().
        M_mono = _monomial_matrix(
            ref_offsets,
            full_mis,
            rscale_eff,
            wrangler.dtype,
            deriv_mi=deriv_mi if any(deriv_mi) else None,
        )
        mats.append(np.ascontiguousarray(scale_val * (M_mono @ P).T))
    return mats


def eval_locals_gemm(wrangler, level_start_target_box_nrs, target_boxes, local_exps):
    """Evaluate Sumpy L2P via one BLAS GEMM per level, or return ``None`` to fall back."""
    if not _cpu_fast_enabled(wrangler):
        return None

    q = wrangler.queue
    geom = _get_host_tree_geometry(wrangler)
    level_starts = _to_host_array(level_start_target_box_nrs, q)
    tboxes_all = _to_host_array(target_boxes, q)

    plan_cache = getattr(wrangler, "_sumpy_l2p_gemm_cache", None)
    if plan_cache is None:
        plan_cache = {}
        wrangler._sumpy_l2p_gemm_cache = plan_cache

    key = (
        _array_layout_cache_token(level_start_target_box_nrs, q),
        _array_layout_cache_token(target_boxes, q),
    )
    level_plans = plan_cache.get(key)
    if level_plans is None:
        level_plans = []
        for lev in range(wrangler.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            boxes = tboxes_all[start:stop]
            checked = _check_level_layout(
                geom["centers"], geom["targets"],
                geom["tgt_starts"], geom["tgt_counts"],
                boxes, wrangler.tree.root_extent, lev,
            )
            if checked is None:
                plan_cache[key] = False
                return None
            boxes_ne, ref_offsets, gather_idx = checked
            if len(boxes_ne) == 0:
                continue
            l2p_mats = _build_algebraic_l2p_matrices(wrangler, lev, ref_offsets)
            if l2p_mats is None:
                plan_cache[key] = False
                return None
            level_plans.append((lev, boxes_ne, gather_idx, l2p_mats))
        plan_cache[key] = level_plans
    elif level_plans is False:
        return None

    pot = wrangler.output_zeros(wrangler._actx)
    if not level_plans:
        return pot

    n_out = len(pot)
    pots_h = [np.zeros(pot[i].shape, dtype=pot[i].dtype) for i in range(n_out)]
    locals_h = local_exps.get(q)

    for lev, boxes_ne, gather_idx, l2p_mats in level_plans:
        level_start_ibox, view_dev = wrangler.local_expansions_view(local_exps, lev)
        view_h = _level_slice_host(locals_h, local_exps, view_dev)
        loc_box = view_h[boxes_ne - level_start_ibox]
        for i in range(n_out):
            pots_h[i][gather_idx] = loc_box @ l2p_mats[i]

    for i in range(n_out):
        evt = cl.enqueue_copy(q, pot[i].data, pots_h[i])
        pot[i].add_event(evt)
    return pot


# }}}


# {{{ M2L: multi-threaded SciPy FFT + zero-codegen preprocess/postprocess on CPU


def _cpu_fft_workers() -> int:
    """Resolve worker thread count for ``scipy.fft`` respecting ``OMP_NUM_THREADS``."""
    raw = os.environ.get("OMP_NUM_THREADS") or os.environ.get("POCL_MAX_PTHREAD_COUNT")
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return -1


def run_cpu_fft_if_eligible(wrangler, input_vec, inverse: bool, wait_for=None):
    """Run ``scipy.fft`` on CPU OpenCL devices unless ``pyvkfft`` is requested."""
    if not _cpu_fast_enabled(wrangler):
        return None
    if os.environ.get("SUMPY_FFT_BACKEND", "").strip().lower() == "pyvkfft":
        return None

    import scipy.fft

    q = wrangler.queue
    if wait_for:
        cl.wait_for_events(list(wait_for))
    arr_h = input_vec.get(q)
    workers = _cpu_fft_workers()
    if inverse:
        out_h = scipy.fft.ifft(arr_h, axis=-1, workers=workers)
    else:
        out_h = scipy.fft.fft(arr_h, axis=-1, workers=workers)
    out_h = np.ascontiguousarray(out_h, dtype=arr_h.dtype)
    return cla.to_device(q, out_h)


_M2L_POINTWISE_CL_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void m2l_pointwise_c128(
    __global const double2 * __restrict__ mpole,
    __global const double2 * __restrict__ tr_data,
    __global const int * __restrict__ tboxes_local,
    __global const int * __restrict__ starts,
    __global const int * __restrict__ sboxes_local,
    __global const int * __restrict__ cids,
    __global double2 * __restrict__ work,
    const int n_tboxes,
    const int n_freq)
{
    int f = get_global_id(0);
    int ti = get_global_id(1);
    if (f >= n_freq || ti >= n_tboxes) return;
    int t_loc = tboxes_local[ti];
    int a = starts[ti];
    int b = starts[ti + 1];
    double acc_re = 0.0;
    double acc_im = 0.0;
    for (int p = a; p < b; ++p) {
        long s = (long)sboxes_local[p] * n_freq + f;
        long c = (long)cids[p] * n_freq + f;
        double2 m = mpole[s];
        double2 d = tr_data[c];
        acc_re += m.x * d.x - m.y * d.y;
        acc_im += m.x * d.y + m.y * d.x;
    }
    work[(long)t_loc * n_freq + f] = (double2)(acc_re, acc_im);
}
"""

# Pair * frequency threshold above which the multi-core OpenCL C kernel beats host NumPy.
_M2L_OPENCL_WORK_THRESHOLD = 200_000


def _get_m2l_pointwise_kernel(wrangler):
    """Return the cached shape-agnostic complex128 pointwise M2L OpenCL kernel."""
    knl = getattr(wrangler.tree_indep, "_m2l_pointwise_kernel", None)
    if knl is None:
        prg = cl.Program(wrangler.queue.context, _M2L_POINTWISE_CL_SRC).build()
        knl = prg.m2l_pointwise_c128
        wrangler.tree_indep._m2l_pointwise_kernel = knl
    return knl


def _m2l_fft_index_maps(m2l_translation, tgt_expn, src_expn):
    """Return ``(n_circ, src_circ_idx, tgt_rev_idx, tgt_degs)`` for FFT M2L."""
    circ_mis, _, _ = m2l_translation._translation_classes_dependent_data_mis(
        tgt_expn, src_expn
    )
    n_circ = len(circ_mis)
    ident_to_idx = {mi: i for i, mi in enumerate(circ_mis)}
    src_circ_idx = np.array(
        [ident_to_idx[mi] for mi in src_expn.get_coefficient_identifiers()],
        dtype=np.intp,
    )
    tgt_ids = list(tgt_expn.get_coefficient_identifiers())
    # VolumeTaylorM2LWithFFT reverses the first n_circ entries before indexing!
    tgt_rev_idx = np.array(
        [n_circ - 1 - ident_to_idx[mi] for mi in tgt_ids],
        dtype=np.intp,
    )
    tgt_degs = np.array([sum(mi) for mi in tgt_ids], dtype=np.intp)
    return n_circ, src_circ_idx, tgt_rev_idx, tgt_degs


def multipole_to_local_cpu_fft(
    wrangler,
    level_start_target_box_nrs,
    target_boxes,
    src_box_starts,
    src_box_lists,
    mpole_exps,
):
    """Evaluate FFT-based VolumeTaylor M2L on host with ``scipy.fft``, or return ``None``."""
    if not _cpu_fast_enabled(wrangler):
        return None
    from sumpy.expansion.m2l import VolumeTaylorM2LWithFFT

    m2l_tr = wrangler.tree_indep.m2l_translation
    if not (type(m2l_tr) is VolumeTaylorM2LWithFFT and wrangler.supports_translation_classes):
        return None

    import scipy.fft

    q = wrangler.queue
    actx = wrangler._actx
    level_starts = _to_host_array(level_start_target_box_nrs, q)
    tr_class_level_starts = wrangler.m2l_translation_class_level_start_box_nrs()

    # Precomputed FFT-domain translation class data (uses scipy.fft via run_opencl_fft override!)
    tr_data_dev_list = wrangler.multipole_to_local_precompute()
    tr_data_cache = getattr(wrangler, "_sumpy_m2l_tr_data_host", None)
    if tr_data_cache is None or tr_data_cache[0] is not tr_data_dev_list:
        tr_data_cache = (tr_data_dev_list, [arr.get(q) for arr in tr_data_dev_list])
        wrangler._sumpy_m2l_tr_data_host = tr_data_cache
    tr_data_host_list = tr_data_cache[1]

    # Cache per-level interaction pair buckets grouped by translation class
    plan_cache = getattr(wrangler, "_sumpy_m2l_cpu_plan_cache", None)
    if plan_cache is None:
        plan_cache = {}
        wrangler._sumpy_m2l_cpu_plan_cache = plan_cache

    key = (
        _array_layout_cache_token(level_start_target_box_nrs, q),
        _array_layout_cache_token(target_boxes, q),
        _array_layout_cache_token(src_box_starts, q),
        _array_layout_cache_token(src_box_lists, q),
    )
    level_plans = plan_cache.get(key)
    if level_plans is None:
        tboxes_all = _to_host_array(target_boxes, q)
        starts_all = _to_host_array(src_box_starts, q)
        lists_all = _to_host_array(src_box_lists, q)
        tr_classes_all = _to_host_array(
            wrangler.translation_classes_data.from_sep_siblings_translation_classes, q
        )
        level_plans = []
        for lev in range(wrangler.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop or tr_class_level_starts[lev] == tr_class_level_starts[lev + 1]:
                continue
            tr_data_h = tr_data_host_list[lev]
            if tr_data_h.size == 0:
                continue

            order = wrangler.level_orders[lev]
            src_expn = wrangler.tree_indep.multipole_expansion(order)
            tgt_expn = wrangler.tree_indep.local_expansion(order)
            if not (
                _is_stock_volume_taylor_mpole(src_expn)
                and _is_stock_volume_taylor_local(tgt_expn)
            ):
                plan_cache[key] = False
                return None
            n_circ, src_circ_idx, tgt_rev_idx, tgt_degs = _m2l_fft_index_maps(
                m2l_tr, tgt_expn, src_expn
            )
            n_fft = int(tr_data_h.shape[-1])
            tboxes_lev = tboxes_all[start:stop]
            starts_lev = starts_all[start : stop + 1]
            counts_lev = np.diff(starts_lev)
            total_pairs = int(np.sum(counts_lev))
            if total_pairs == 0:
                continue

            pair_tboxes = np.repeat(tboxes_lev, counts_lev)
            s0, s1 = int(starts_lev[0]), int(starts_lev[-1])
            pair_sboxes = lists_all[s0:s1]
            pair_tr_cls = tr_classes_all[s0:s1] - int(tr_class_level_starts[lev])

            # Group pairs by translation class for vectorized contiguous multiplication
            order_cls = np.argsort(pair_tr_cls, kind="mergesort")
            cls_sorted = pair_tr_cls[order_cls]
            t_sorted = pair_tboxes[order_cls]
            s_sorted = pair_sboxes[order_cls]
            uniq_cls, cls_starts = np.unique(cls_sorted, return_index=True)
            cls_ends = np.append(cls_starts[1:], len(cls_sorted))
            # For fixed displacement class cid, target boxes are typically unique,
            # allowing vectorized fancy-index += instead of scalar np.add.at.
            cls_unique_t = [
                len(np.unique(t_sorted[a:b])) == (b - a)
                for a, b in zip(cls_starts, cls_ends, strict=True)
            ]
            max_cls_len = int(np.max(cls_ends - cls_starts)) if len(uniq_cls) else 0

            # Also keep compact CSR arrays for multi-core OpenCL pointwise M2L on large levels
            csr_starts = np.ascontiguousarray(starts_lev - s0, dtype=np.int32)
            csr_tboxes = np.ascontiguousarray(tboxes_lev, dtype=np.int32)
            csr_sboxes = np.ascontiguousarray(pair_sboxes, dtype=np.int32)
            csr_cids = np.ascontiguousarray(pair_tr_cls, dtype=np.int32)

            level_plans.append((
                lev, n_circ, n_fft, src_circ_idx, tgt_rev_idx, tgt_degs,
                uniq_cls, cls_starts, cls_ends, cls_unique_t, max_cls_len,
                t_sorted, s_sorted, total_pairs,
                csr_tboxes, csr_starts, csr_sboxes, csr_cids,
            ))
        plan_cache[key] = level_plans
    elif level_plans is False:
        return None

    local_exps = wrangler.local_expansion_zeros(actx)
    if not level_plans:
        return local_exps

    mpoles_h = mpole_exps.get(q)
    locals_h = np.zeros(local_exps.shape, dtype=local_exps.dtype)
    workers = _cpu_fft_workers()
    base_knl = wrangler.tree_indep.target_kernels[0].get_base_kernel()
    use_real_fft = (
        np.issubdtype(mpoles_h.dtype, np.floating)
        and np.issubdtype(locals_h.dtype, np.floating)
        and not base_knl.is_complex_valued
    )

    cl_buf_cache = getattr(wrangler, "_sumpy_m2l_cl_buf_cache", None)
    if cl_buf_cache is None:
        cl_buf_cache = {}
        wrangler._sumpy_m2l_cl_buf_cache = cl_buf_cache

    for (
        lev, n_circ, n_fft, src_circ_idx, tgt_rev_idx, tgt_degs,
        uniq_cls, cls_starts, cls_ends, cls_unique_t, max_cls_len,
        t_sorted, s_sorted, total_pairs,
        csr_tboxes, csr_starts, csr_sboxes, csr_cids,
    ) in level_plans:
        src_start_ibox, src_view_dev = wrangler.multipole_expansions_view(mpole_exps, lev)
        tgt_start_ibox, tgt_view_dev = wrangler.local_expansions_view(local_exps, lev)
        src_view_h = _level_slice_host(mpoles_h, mpole_exps, src_view_dev)
        tgt_view_h = _level_slice_host(locals_h, local_exps, tgt_view_dev)

        tr_data_h = tr_data_host_list[lev]
        fft_dtype = tr_data_h.dtype
        n_src_boxes = src_view_h.shape[0]
        n_tgt_boxes = tgt_view_h.shape[0]

        # 1. Preprocess multipoles (scatter into zero-padded circulant array) + forward FFT
        if use_real_fft:
            preproc_r = np.zeros((n_src_boxes, n_fft), dtype=src_view_h.dtype)
            preproc_r[:, src_circ_idx] = src_view_h
            mpole_fft = scipy.fft.rfft(preproc_r, axis=-1, workers=workers)
            n_freq = mpole_fft.shape[1]
            tr_use = np.ascontiguousarray(tr_data_h[:, :n_freq])
        else:
            preproc = np.zeros((n_src_boxes, n_fft), dtype=fft_dtype)
            preproc[:, src_circ_idx] = src_view_h
            mpole_fft = scipy.fft.fft(preproc, axis=-1, workers=workers)
            n_freq = n_fft
            tr_use = tr_data_h

        # 2. Accumulate M2L interactions in FFT domain:
        # Use multi-core shape-agnostic OpenCL C kernel on large 3D levels,
        # or zero-launch host NumPy on small levels.
        use_cl_m2l = (
            mpole_fft.dtype == np.complex128
            and tr_use.dtype == np.complex128
            and total_pairs * n_freq >= _M2L_OPENCL_WORK_THRESHOLD
        )
        if use_cl_m2l:
            cl_key = (key, lev, n_freq, int(src_start_ibox), int(tgt_start_ibox))
            cl_entry = cl_buf_cache.get(cl_key)
            if cl_entry is None:
                t_loc_d = cla.to_device(q, np.ascontiguousarray(csr_tboxes - tgt_start_ibox, dtype=np.int32))
                s_loc_d = cla.to_device(q, np.ascontiguousarray(csr_sboxes - src_start_ibox, dtype=np.int32))
                st_d = cla.to_device(q, csr_starts)
                cid_d = cla.to_device(q, csr_cids)
                tr_d = cla.to_device(q, np.ascontiguousarray(tr_use, dtype=np.complex128))
                cl_entry = (t_loc_d, st_d, s_loc_d, cid_d, tr_d)
                cl_buf_cache[cl_key] = cl_entry
            t_loc_d, st_d, s_loc_d, cid_d, tr_d = cl_entry
            mp_d = cla.to_device(q, np.ascontiguousarray(mpole_fft, dtype=np.complex128))
            work_d = cla.zeros(q, (n_tgt_boxes, n_freq), dtype=np.complex128)
            knl = _get_m2l_pointwise_kernel(wrangler)
            n_tb = int(len(csr_tboxes))
            g0 = ((n_freq + 63) // 64) * 64
            knl(
                q,
                (g0, n_tb),
                (64, 1),
                mp_d.data,
                tr_d.data,
                t_loc_d.data,
                st_d.data,
                s_loc_d.data,
                cid_d.data,
                work_d.data,
                np.int32(n_tb),
                np.int32(n_freq),
            )
            work_fft = work_d.get(q)
        else:
            work_fft = np.zeros((n_tgt_boxes, n_freq), dtype=mpole_fft.dtype)
            scratch = np.empty((max_cls_len, n_freq), dtype=mpole_fft.dtype)
            t_local_all = t_sorted - tgt_start_ibox
            s_local_all = s_sorted - src_start_ibox
            for cid, a, b, is_uniq in zip(uniq_cls, cls_starts, cls_ends, cls_unique_t, strict=True):
                n_p = b - a
                t_loc = t_local_all[a:b]
                s_loc = s_local_all[a:b]
                buf = scratch[:n_p]
                np.take(mpole_fft, s_loc, axis=0, out=buf)
                buf *= tr_use[cid]
                if is_uniq:
                    work_fft[t_loc] += buf
                else:
                    np.add.at(work_fft, t_loc, buf)

        # 3. Inverse FFT + postprocess (reverse first n_circ entries & gather target indices)
        if use_real_fft:
            work_time = scipy.fft.irfft(work_fft, n=n_fft, axis=-1, workers=workers)
            tgt_view_h[:] = work_time[:, tgt_rev_idx]
        else:
            work_time = scipy.fft.ifft(work_fft, axis=-1, workers=workers)
            extracted = work_time[:, tgt_rev_idx]
            if np.issubdtype(tgt_view_h.dtype, np.floating):
                extracted = extracted.real
            tgt_view_h[:] = extracted

    evt = cl.enqueue_copy(q, local_exps.data, locals_h)
    local_exps.add_event(evt)
    return local_exps


# }}}
