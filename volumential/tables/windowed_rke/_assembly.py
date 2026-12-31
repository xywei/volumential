# SPDX-License-Identifier: MIT
"""Channel family disk caching, smooth remainder integration, and assembly."""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.tables.windowed_rke._profiles import (
    _CHANNEL_CACHE_FORMAT_VERSION,
    _REAL_TABLE_IMAG_REL_TOL,
    WINDOW_COVERAGE_RELATIVE_TOLERANCE,
    RKEWindowConditioningError,
    RKEWindowCoverageError,
    _box_extent,
    _parse_windowed_kernel_name,
    _RadialProfile,
    _real_parameter_unit_kernel,
    _real_parameter_unit_kernel_deriv,
    _require_deriv_spec,
    _require_dim_q_order,
    _require_dimension,
    _require_finite_nonzero_zeta,
    _require_finite_positive,
    _require_integer,
    _windowed_coefficients,
    damped_kernel_deriv_radial,
    damped_kernel_radial,
    windowed_deriv_remainder_profile,
    windowed_remainder_profile,
)
from volumential.tables.windowed_rke._separable import (
    separable_windowed_channel_family_batch,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from volumential.tables.table import NearFieldInteractionTable


def _current_separable_batch_fn():
    pkg = sys.modules.get("volumential.tables.windowed_rke")
    if pkg is not None:
        fn = getattr(pkg, "separable_windowed_channel_family_batch", None)
        if fn is not None:
            return fn
    return separable_windowed_channel_family_batch


def _windowed_channel_skeleton(
    dim: int,
    q_order: int,
    source_box_level: int,
    root_extent: float,
    window_theta: float,
    m: int,
    *,
    deriv_axis: int | None = None,
) -> NearFieldInteractionTable:
    from sumpy.kernel import AxisTargetDerivative, LaplaceKernel

    from volumential.tables.table import NearFieldInteractionTable

    box_extent = float(root_extent) * 0.5**source_box_level
    skel_knl: Any = LaplaceKernel(dim)
    if deriv_axis is not None:
        skel_knl = AxisTargetDerivative(int(deriv_axis), skel_knl)
    tbl = NearFieldInteractionTable(
        dim=dim,
        quad_order=q_order,
        dtype=np.float64,
        sumpy_kernel=skel_knl,
        derive_kernel_func=False,
        source_box_extent=box_extent,
        progress_bar=False,
    )
    tbl.source_box_level = source_box_level
    tbl.window_theta = float(window_theta)
    tbl.channel_index = int(m)
    return tbl


def _reduced_entry_groups(
    table: NearFieldInteractionTable, entry_ids: np.ndarray | None = None
) -> tuple[np.ndarray, dict[tuple[int, int], list[tuple[int, int]]]]:
    ids = (
        np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
        if entry_ids is None
        else np.asarray(entry_ids, dtype=np.int64)
    )
    n_pairs, n_q = np.int64(table.n_pairs), np.int64(table.n_q_points)
    cases = (ids // n_pairs).astype(np.int64)
    rem = ids % n_pairs
    smodes = (rem // n_q).astype(np.int64)
    tpts = (rem % n_q).astype(np.int64)
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for pos in range(len(ids)):
        groups.setdefault((int(cases[pos]), int(tpts[pos])), []).append(
            (pos, int(smodes[pos]))
        )
    return ids, groups


def _channel_family_cache_path(
    cache_path: str | Path,
    dim: int,
    q_order: int,
    source_box_level: int,
    root_extent: float,
    window_theta: float,
    p_star: int,
    heat_order: int,
    *,
    deriv_axis: int | None = None,
) -> Path:
    suffix = "" if deriv_axis is None else f"|da{int(deriv_axis)}"
    key_str = (
        f"v{_CHANNEL_CACHE_FORMAT_VERSION}|d{dim}|q{q_order}|l{source_box_level}|"
        f"r{float(root_extent):.17g}|t{float(window_theta):.17g}|"
        f"p{p_star}|h{heat_order}{suffix}"
    )
    digest = hashlib.sha256(key_str.encode("ascii")).hexdigest()[:24]
    cache_dir = Path(f"{cache_path}.windowed")
    return cache_dir / f"family_{digest}.npz"


def _load_channel_data(
    fpath: Path, entry_ids: np.ndarray, n_channels: int
) -> np.ndarray | None:
    """The ``(n_channels, n_entries)`` data in *fpath*, or *None* if unusable."""
    if not fpath.exists():
        return None
    try:
        with np.load(fpath, allow_pickle=False) as arc:
            saved_ids = arc["entry_ids"]
            saved_data = arc["channel_data"]
            saved_sha = str(arc["sha256"].item())
        if (
            np.array_equal(saved_ids, entry_ids)
            and saved_data.shape == (n_channels, len(entry_ids))
            and np.all(np.isfinite(saved_data))
            and hashlib.sha256(saved_data.tobytes()).hexdigest() == saved_sha
        ):
            return saved_data
    except Exception:
        pass
    return None


def _store_channel_data(
    fpath: Path, entry_ids: np.ndarray, channel_data: np.ndarray
) -> None:
    """Publish channel data to *fpath* atomically, with its checksum."""
    fpath.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(channel_data.tobytes()).hexdigest()
    fd, tmp_name = tempfile.mkstemp(dir=fpath.parent, suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez(
            tmp_name,
            entry_ids=entry_ids,
            channel_data=channel_data,
            sha256=np.array(sha),
        )
        os.replace(tmp_name, fpath)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _build_or_load_channel_family(
    cache_path: str | Path,
    dim: int,
    q_order: int,
    *,
    source_box_level: int,
    root_extent: float,
    window_theta: float,
    p_star: int,
    heat_order: int = 16,
    force_recompute: bool = False,
    deriv_axis: int | None = None,
) -> tuple[NearFieldInteractionTable, np.ndarray, np.ndarray]:
    """Return ``(skeleton_table, entry_ids, channel_data[p_star, n_entries])``."""
    base = _windowed_channel_skeleton(
        dim,
        q_order,
        source_box_level,
        root_extent,
        window_theta,
        0,
        deriv_axis=deriv_axis,
    )
    entry_ids, groups = _reduced_entry_groups(base)
    fpath = _channel_family_cache_path(
        cache_path,
        dim,
        q_order,
        source_box_level,
        root_extent,
        window_theta,
        p_star,
        heat_order,
        deriv_axis=deriv_axis,
    )

    if not force_recompute:
        saved_data = _load_channel_data(fpath, entry_ids, p_star)
        if saved_data is not None:
            return base, entry_ids, saved_data

    keys = list(groups.keys())
    targets = np.asarray(
        [base.find_target_point(t, c) for c, t in keys], dtype=np.float64
    )
    batch_fn = _current_separable_batch_fn()
    batch_kw: dict[str, Any] = {
        "dim": dim,
        "q_order": q_order,
        "source_box_extent": float(base.source_box_extent),
        "window_theta": window_theta,
        "p_star": p_star,
        "quadrature_order": heat_order,
    }
    if deriv_axis is not None:
        batch_kw["deriv_axis"] = int(deriv_axis)
        batch_kw["deriv_kind"] = "target"
    batch = batch_fn(targets, **batch_kw)
    modes = np.asarray(base._get_all_mode_axes(), dtype=np.int64)
    channel_data = np.empty((p_star, len(entry_ids)), dtype=np.float64)
    for idx, key in enumerate(keys):
        positions, smodes = np.asarray(groups[key], dtype=np.int64).T
        channel_data[:, positions] = batch[idx][(slice(None), *modes[smodes].T)]

    _store_channel_data(fpath, entry_ids, channel_data)
    return base, entry_ids, channel_data


def get_windowed_channel_table(
    cache_path: str | pathlib.Path,
    dim: int,
    q_order: int,
    m: int,
    *,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    window_theta: float = 16.0,
    force_recompute: bool = False,
    deriv_axis: int | None = None,
) -> NearFieldInteractionTable:
    """Return the cached normalized windowed channel table ``psi_m``."""
    dim, q_order = _require_dim_q_order(dim, q_order)
    m = _require_integer("m", m, minimum=0)
    source_box_level = _require_integer(
        "source_box_level", source_box_level, minimum=0
    )
    window_theta = _require_finite_positive("window_theta", window_theta)
    d_axis, _ = _require_deriv_spec(dim, deriv_axis, None)
    base, entry_ids, data = _build_or_load_channel_family(
        cache_path,
        dim,
        q_order,
        source_box_level=source_box_level,
        root_extent=root_extent,
        window_theta=window_theta,
        p_star=m + 1,
        force_recompute=force_recompute,
        deriv_axis=d_axis,
    )
    base.channel_index = m
    base.set_reduced_table_data(entry_ids, data[m])
    base.is_built = True
    return base


def _build_radial_ppoly(
    fn: _RadialProfile,
    r_min: float,
    r_max: float,
    r_cut: float,
    *,
    deg: int = 12,
    tol: float = 1.0e-14,
) -> _RadialProfile:
    """Build an adaptive piecewise Chebyshev interpolant of 1D radial *fn*.

    Evaluates directly in the Chebyshev basis via Clenshaw's recurrence (no
    monomial Vandermonde conversion), so the Chebyshev tail check certifies the
    actual evaluated polynomial to *tol*.
    """
    k = np.arange(deg + 1)
    t_nodes = np.cos(np.pi * k / deg)
    c_mat = np.cos(np.outer(k, k) * np.pi / deg)
    w_dct = np.full(deg + 1, 2.0 / deg)
    w_dct[0] = 1.0 / deg
    w_dct[-1] = 1.0 / deg
    t_mat = c_mat * w_dct[None, :]
    t_mat[0, :] *= 0.5
    t_mat[-1, :] *= 0.5

    r_lo = max(0.0, float(r_min) * 0.999)
    r_hi = float(r_max) * 1.001 + 1.0e-9
    if r_lo < r_cut < r_hi:
        edges = list(np.linspace(r_lo, r_cut, 9))
        edges.extend(np.linspace(r_cut, r_hi, 9)[1:])
    else:
        edges = list(np.linspace(r_lo, r_hi, 13))
    work = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    done: list[tuple[float, float, np.ndarray]] = []
    for _ in range(10):
        if not work:
            break
        pa_arr = np.array([p[0] for p in work], dtype=np.float64)
        pb_arr = np.array([p[1] for p in work], dtype=np.float64)
        pts = (
            0.5 * (pa_arr + pb_arr)[:, None]
            + 0.5 * (pb_arr - pa_arr)[:, None] * t_nodes[None, :]
        )
        vals = np.asarray(fn(pts.ravel())).reshape(len(work), deg + 1)
        cheb_c = vals @ t_mat.T
        next_work = []
        for idx, (pa, pb) in enumerate(work):
            c = cheb_c[idx]
            scale = max(float(np.max(np.abs(c))), 1.0e-30)
            if float(np.max(np.abs(c[-2:]))) > tol * scale and (pb - pa) > 1.0e-6:
                mid = 0.5 * (pa + pb)
                next_work.append((pa, mid))
                next_work.append((mid, pb))
            else:
                done.append((pa, pb, c))
        work = next_work
    for pa, pb in work:
        pts = 0.5 * (pa + pb) + 0.5 * (pb - pa) * t_nodes
        done.append((pa, pb, np.asarray(fn(pts)) @ t_mat.T))
    done.sort(key=lambda item: item[0])
    ea = np.array([d[0] for d in done], dtype=np.float64)
    eb = np.array([d[1] for d in done], dtype=np.float64)
    mid2 = ea + eb
    inv_h = 1.0 / (eb - ea)
    coeffs = np.ascontiguousarray(np.stack([d[2] for d in done], axis=0))
    n_panels = len(done)

    def _eval(r):
        r_arr = np.asarray(r, dtype=np.float64)
        r_flat = r_arr.ravel()
        idx = np.clip(
            np.searchsorted(ea, r_flat, side="right") - 1, 0, n_panels - 1
        )
        u = (2.0 * r_flat - mid2[idx]) * inv_h[idx]
        two_u = 2.0 * u
        b1 = np.zeros(r_flat.size, dtype=coeffs.dtype)
        b2 = np.zeros(r_flat.size, dtype=coeffs.dtype)
        for j in range(deg, 0, -1):
            b0 = two_u * b1 - b2 + coeffs[idx, j]
            b2 = b1
            b1 = b0
        res = u * b1 - b2 + coeffs[idx, 0]
        return res.reshape(r_arr.shape)

    return _eval


def _smooth_remainder_entry_values(
    table: NearFieldInteractionTable,
    entry_ids: np.ndarray,
    remainder_radial: _RadialProfile,
    n_nodes: int,
    *,
    window_scale: float | None = None,
    theta_abs: float = 0.0,
    gauss_rule: Callable[[int], tuple[np.ndarray, np.ndarray]] = (
        np.polynomial.legendre.leggauss
    ),
    interpolate: bool = True,
    deriv_axis: int | None = None,
    deriv_sign: float = 1.0,
) -> np.ndarray:
    """Integrate the smooth remainder over unique ``(case, target)`` groups
    using batched tensor-product BLAS contractions.

    :arg gauss_rule: gives the nodes and weights on ``[-1, 1]``.
    :arg interpolate: whether a large 3D workload may evaluate an interpolant
        of *remainder_radial* in its place.
    """
    dim = int(table.dim)
    q = int(table.quad_order)
    extent = float(table.source_box_extent)

    entry_ids = np.asarray(entry_ids, dtype=np.int64)
    if entry_ids.size == 0:
        return np.zeros(0, dtype=np.complex128)

    _, groups = _reduced_entry_groups(table, entry_ids)
    mode_axes = np.asarray(table._get_all_mode_axes(), dtype=np.int64)

    keys = list(groups.keys())
    targets = np.asarray(
        [table.find_target_point(t, c) for c, t in keys], dtype=np.float64
    )

    if q > 1:
        xi = np.asarray(
            [p[dim - 1] for p in table.q_points[:q]], dtype=np.float64
        )
        bary_w = barycentric_lagrange_weights(xi)
    else:
        xi = None
        bary_w = None

    def _run_bucket(
        bucket_indices: np.ndarray, bucket_n: int, eval_fn: _RadialProfile
    ):
        if bucket_indices.size == 0:
            return
        gl_x, gl_w = gauss_rule(bucket_n)
        axis_nodes = 0.5 * extent * (gl_x + 1.0)
        axis_weights = 0.5 * extent * gl_w
        if q > 1 and xi is not None:
            basis_mat = evaluate_lagrange_basis_1d_all(
                xi, axis_nodes, weights=bary_w
            )
        else:
            basis_mat = np.ones((1, bucket_n), dtype=np.float64)
        bw_mat = np.ascontiguousarray(
            basis_mat * axis_weights[None, :], dtype=np.float64
        )
        bw_mat_t = np.ascontiguousarray(bw_mat.T)
        grids = np.meshgrid(*([axis_nodes] * dim), indexing="ij")

        chunk = 64 if dim == 2 else 16
        for start in range(0, len(bucket_indices), chunk):
            sub_idx = bucket_indices[start : start + chunk]
            t_batch = targets[sub_idx]  # (B, dim)
            b_cnt = len(sub_idx)
            r2 = np.zeros((b_cnt, *grids[0].shape), dtype=np.float64)
            deriv_disp = None
            for ax in range(dim):
                diff = grids[ax][None, ...] - t_batch[:, ax].reshape(
                    (b_cnt,) + (1,) * dim
                )
                r2 += diff * diff
                if deriv_axis is not None and ax == deriv_axis:
                    deriv_disp = (-deriv_sign) * diff
            rem_vals = np.asarray(eval_fn(np.sqrt(r2)))  # (B, n, ..., n)
            if deriv_disp is not None:
                rem_vals = rem_vals * deriv_disp

            if dim == 2:
                mode_tables = (bw_mat @ rem_vals) @ bw_mat_t
            else:
                t1 = (
                    rem_vals.reshape(b_cnt * bucket_n * bucket_n, bucket_n)
                    @ bw_mat_t
                ).reshape(b_cnt, bucket_n, bucket_n, q)
                t2 = np.matmul(
                    bw_mat, t1.reshape(b_cnt * bucket_n, bucket_n, q)
                ).reshape(b_cnt, bucket_n, q, q)
                mode_tables = np.matmul(
                    bw_mat, t2.reshape(b_cnt, bucket_n, q * q)
                ).reshape(b_cnt, q, q, q)

            for local_i, g_idx in enumerate(sub_idx):
                positions, sm_idx = np.asarray(
                    groups[keys[int(g_idx)]], dtype=np.int64
                ).T
                values[positions] = mode_tables[local_i][tuple(mode_axes[sm_idx].T)]

    values = np.zeros(len(entry_ids), dtype=np.complex128)
    # Split targets into near-window vs far (Gaussian window < 1e-18 identically)
    n_far = n_nodes
    if window_scale is not None:
        far_candidate = max(12, 2 * q, int(np.ceil(theta_abs / 2.0)) + 10)
        if far_candidate == q or (far_candidate % 2 == 1 and q % 2 == 1):
            far_candidate += 1
        n_far = min(n_nodes, far_candidate)

    if window_scale is not None and n_far < n_nodes:
        clamped = np.clip(targets, 0.0, extent)
        min_d2 = np.sum((targets - clamped) ** 2, axis=1)
        far_mask = min_d2 > 160.0 * float(window_scale)
        near_idx = np.flatnonzero(~far_mask)
        far_idx = np.flatnonzero(far_mask)
    else:
        near_idx = np.arange(len(keys), dtype=np.int64)
        far_idx = np.empty(0, dtype=np.int64)

    # For large 3D workloads, approximate the smooth 1D radial remainder with an
    # adaptive piecewise Chebyshev interpolant certified to 1e-14.
    eval_fn: _RadialProfile = remainder_radial
    if (
        interpolate
        and dim == 3
        and (near_idx.size * (n_nodes**3) + far_idx.size * (n_far**3)) > 200_000
    ):
        gl_x_hi, _ = gauss_rule(n_nodes)
        ax_hi = 0.5 * extent * (gl_x_hi + 1.0)
        # Exact radial bounds over the quadrature grid
        min_axis_d = np.min(
            np.abs(targets[:, :, None] - ax_hi[None, None, :]), axis=2
        )
        r_min_est = float(np.min(np.sqrt(np.sum(min_axis_d**2, axis=1))))
        max_axis_d = np.maximum(np.abs(targets), np.abs(targets - extent))
        r_max_est = float(np.max(np.sqrt(np.sum(max_axis_d**2, axis=1))))
        r_cut = (
            14.0 * np.sqrt(float(window_scale))
            if window_scale is not None
            else 0.5 * r_max_est
        )
        eval_fn = _build_radial_ppoly(remainder_radial, r_min_est, r_max_est, r_cut)

    _run_bucket(near_idx, n_nodes, eval_fn)
    _run_bucket(far_idx, n_far, eval_fn)
    return values


def _resolve_smooth_quad_order(
    smooth_quad_order: int | None,
    q_order: int,
    theta_abs: float,
    window_theta: float,
) -> int:
    if smooth_quad_order is None:
        smooth_quad_order = max(
            16,
            2 * q_order,
            int(np.ceil(theta_abs / 2.0)) + 16,
            int(np.ceil(1.25 * window_theta)) + 8,
        )
    if smooth_quad_order == q_order or (
        smooth_quad_order % 2 == 1 and q_order % 2 == 1
    ):
        smooth_quad_order += 1
    return smooth_quad_order


def _finalize_assembled_table(
    base: NearFieldInteractionTable,
    entry_ids: np.ndarray,
    values: np.ndarray,
    result_dtype: Any,
    *,
    source_box_extent: float | None = None,
    source_box_level: int = 0,
    preserve_symmetry_kernel: bool = False,
) -> NearFieldInteractionTable:
    from volumential.tables.table import NearFieldInteractionTable

    extent = (
        float(base.source_box_extent)
        if source_box_extent is None
        else float(source_box_extent)
    )
    scale = extent / float(base.source_box_extent)
    tbl = NearFieldInteractionTable(
        dim=int(base.dim),
        quad_order=int(base.quad_order),
        dtype=result_dtype,
        sumpy_kernel=base.integral_knl if preserve_symmetry_kernel else None,
        derive_kernel_func=False,
        source_box_extent=extent,
        precomputed_q_points=base.q_points * scale,
        progress_bar=False,
    )
    tbl.kernel_type = None
    tbl.kernel_func = None
    tbl.source_box_level = int(source_box_level)
    tbl.set_reduced_table_data(entry_ids, np.asarray(values, dtype=result_dtype))
    tbl.build_routing = None
    tbl.build_fallback_reason = None
    tbl.builder_revision = None
    tbl.is_built = True
    return tbl


def _assemble_windowed_unit(
    cache_path: str | pathlib.Path,
    dim: int,
    q_order: int,
    zeta_unit: complex,
    unit_kernel_radial: _RadialProfile,
    *,
    physical_zeta: complex | None = None,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    window_theta: float = 16.0,
    p_star: int = 6,
    smooth_quad_order: int | None = None,
    max_condition: float = 1.0e6,
    force_channel_recompute: bool = False,
    heat_order: int = 16,
    result_dtype: Any = np.complex128,
    deriv_axis: int | None = None,
    deriv_kind: str | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    dim, q_order = _require_dim_q_order(dim, q_order)
    d_axis, d_kind = _require_deriv_spec(dim, deriv_axis, deriv_kind)
    source_box_level = _require_integer(
        "source_box_level", source_box_level, minimum=0
    )
    p_star = _require_integer("p_star", p_star, minimum=1)
    if smooth_quad_order is not None:
        smooth_quad_order = _require_integer(
            "smooth_quad_order", smooth_quad_order, minimum=1
        )
    window_theta = _require_finite_positive("window_theta", window_theta)
    max_condition = _require_finite_positive("max_condition", max_condition)
    zeta_unit = _require_finite_nonzero_zeta(zeta_unit)
    box_extent = _box_extent(root_extent, source_box_level)
    window_scale = (box_extent / window_theta) ** 2
    theta_abs = float(np.sqrt(abs(zeta_unit)))
    if theta_abs > window_theta * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
        raise RKEWindowCoverageError(
            f"local parameter |zeta|**0.5 * b = {theta_abs:g} exceeds "
            f"window_theta = {window_theta:g}"
        )

    smooth_quad_order = _resolve_smooth_quad_order(
        smooth_quad_order, q_order, theta_abs, window_theta
    )
    # Assemble on the unit reference box [0, 1]^d so a single cached channel
    # family serves every tree level and arbitrary box_extent > 0 without
    # float64 scaling loss; physical entries scale by box_extent**(2 - order).
    unit_base, entry_ids, channel_data = _build_or_load_channel_family(
        cache_path,
        dim,
        q_order,
        source_box_level=0,
        root_extent=1.0,
        window_theta=window_theta,
        p_star=p_star,
        heat_order=heat_order,
        force_recompute=force_channel_recompute,
        deriv_axis=d_axis,
    )
    window_scale_unit = 1.0 / (window_theta * window_theta)

    prefactor = 1.0 / (2.0 * np.pi) if dim == 2 else 1.0 / (4.0 * np.pi)
    coefficients = _windowed_coefficients(zeta_unit * window_scale_unit, p_star)
    deriv_sign = 1.0 if d_kind != "source" else -1.0
    if d_axis is None:
        remainder_radial = windowed_remainder_profile(
            dim, zeta_unit, unit_kernel_radial, window_scale_unit, p_star
        )
    else:
        remainder_radial = windowed_deriv_remainder_profile(
            dim, zeta_unit, unit_kernel_radial, window_scale_unit, p_star
        )
    remainder_values = _smooth_remainder_entry_values(
        unit_base,
        entry_ids,
        remainder_radial,
        smooth_quad_order,
        window_scale=window_scale_unit,
        theta_abs=theta_abs,
        deriv_axis=d_axis,
        deriv_sign=deriv_sign,
    )

    # Vectorized GEMV recombination across p_star channels, then scale to box
    scaled_coeffs = prefactor * coefficients
    area_scale = box_extent * box_extent
    entry_scale = box_extent if d_axis is not None else area_scale
    per_channel_peak = [
        float(
            entry_scale * abs(scaled_coeffs[m]) * np.max(np.abs(channel_data[m]))
        )
        if entry_ids.size
        else 0.0
        for m in range(p_star)
    ]
    ch_sum = deriv_sign * (scaled_coeffs @ channel_data)
    values = entry_scale * (remainder_values + ch_sum)
    if not np.all(np.isfinite(values)):
        raise RuntimeError("windowed assembly produced non-finite entries")

    remainder_peak = (
        float(entry_scale * np.max(np.abs(remainder_values))) if values.size else 0.0
    )
    max_entry = float(np.max(np.abs(values))) if values.size else 0.0
    condition = (sum(per_channel_peak) + remainder_peak) / max(max_entry, 1.0e-300)
    if condition > max_condition:
        raise RKEWindowConditioningError(
            f"ill-conditioned windowed assembly (condition {condition:.3e} "
            f"> {max_condition:.1e})"
        )

    max_imag = float(np.max(np.abs(values.imag))) if values.size else 0.0
    if np.dtype(result_dtype) == np.dtype(np.float64):
        ref_scale = max(float(np.max(np.abs(values.real))), 1.0e-300)
        if max_imag > _REAL_TABLE_IMAG_REL_TOL * ref_scale:
            raise RuntimeError(
                "assembled real table has non-negligible imaginary part "
                f"({max_imag:g})"
            )
        values = np.ascontiguousarray(values.real)

    result = _finalize_assembled_table(
        unit_base,
        entry_ids,
        values,
        result_dtype,
        source_box_extent=box_extent,
        source_box_level=source_box_level,
        preserve_symmetry_kernel=d_axis is not None,
    )
    diag_zeta = (
        physical_zeta
        if physical_zeta is not None
        else (zeta_unit / area_scale if area_scale > 0.0 else complex("nan"))
    )
    cert: dict[str, Any] = {
        "kernel_type": None,
        "parameter": None,
        "zeta": repr(diag_zeta),
        "zeta_real": float(diag_zeta.real),
        "zeta_imag": float(diag_zeta.imag),
        "theta": theta_abs,
        "dim": dim,
        "q_order": q_order,
        "source_box_level": source_box_level,
        "window_theta": window_theta,
        "window_scale_t_w": float(window_scale),
        "p_star": p_star,
        "smooth_quad_order": smooth_quad_order,
        "coefficient_bound": float(np.max(np.abs(coefficients))),
        "per_channel_peak": per_channel_peak,
        "remainder_peak": remainder_peak,
        "condition_number": float(condition),
        "truncation_tail_bound": 0.0,
        "assembled_max_abs_imag": max_imag,
        "channel_builder": "separable",
        "channel_quadrature_orders": {"heat": heat_order},
    }
    if d_axis is not None:
        cert["deriv_axis"] = d_axis
        cert["deriv_kind"] = d_kind
    return result, cert


def assemble_windowed_parameterized_table(
    cache_path: str | pathlib.Path,
    dim: int,
    kernel_type: str,
    q_order: int,
    parameter: float,
    *,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    window_theta: float = 16.0,
    p_star: int = 6,
    smooth_quad_order: int | None = None,
    max_condition: float = 1.0e6,
    force_channel_recompute: bool = False,
    heat_order: int = 16,
    deriv_axis: int | None = None,
    deriv_kind: str | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble a certified fixed-parameter near-field table from channels.

    Supports ``"Helmholtz"`` (outgoing, ``k = parameter``) and ``"Yukawa"``
    (``lam = parameter``) potentials and their first target/source axis
    derivatives (e.g. ``"Yukawa-Dx"``, ``"Helmholtz-SrcDz"``, or via
    ``deriv_axis``/``deriv_kind``) in 2D and 3D for arbitrary ``q_order >= 1``
    and ``window_theta > 0``.
    """
    dim, q_order = _require_dim_q_order(dim, q_order)
    base_family, d_axis, d_kind = _parse_windowed_kernel_name(
        dim, kernel_type, deriv_axis, deriv_kind
    )
    source_box_level = _require_integer(
        "source_box_level", source_box_level, minimum=0
    )
    window_theta = _require_finite_positive("window_theta", window_theta)
    parameter = _require_finite_positive("parameter", parameter)
    theta = parameter * _box_extent(root_extent, source_box_level)
    if theta > window_theta * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
        raise RKEWindowCoverageError(
            f"local parameter theta = {theta:g} exceeds "
            f"window_theta = {window_theta:g}"
        )
    if d_axis is None:
        zeta_unit, result_dtype, unit_kernel_radial = _real_parameter_unit_kernel(
            dim, base_family, theta
        )
    else:
        zeta_unit, result_dtype, unit_kernel_radial = (
            _real_parameter_unit_kernel_deriv(dim, base_family, theta)
        )
    try:
        param_sq = parameter * parameter
        phys_zeta = complex(param_sq if base_family == "Yukawa" else -param_sq)
    except OverflowError:
        phys_zeta = complex(
            float("inf") if base_family == "Yukawa" else float("-inf")
        )
    table, cert = _assemble_windowed_unit(
        cache_path,
        dim,
        q_order,
        zeta_unit,
        unit_kernel_radial,
        physical_zeta=phys_zeta,
        source_box_level=source_box_level,
        root_extent=root_extent,
        window_theta=window_theta,
        p_star=p_star,
        smooth_quad_order=smooth_quad_order,
        max_condition=max_condition,
        force_channel_recompute=force_channel_recompute,
        heat_order=heat_order,
        result_dtype=result_dtype,
        deriv_axis=d_axis,
        deriv_kind=d_kind,
    )
    table._table_cache_request_kernel_type = kernel_type
    table._table_kernel_parameters = {
        "k" if base_family == "Helmholtz" else "lam": float(parameter)
    }
    cert.update(kernel_type=kernel_type, parameter=parameter, theta=theta)
    return table, cert


def assemble_windowed_damped_table(
    cache_path: str | pathlib.Path,
    dim: int,
    q_order: int,
    zeta: complex,
    *,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    window_theta: float = 16.0,
    p_star: int = 6,
    smooth_quad_order: int | None = None,
    max_condition: float = 1.0e6,
    force_channel_recompute: bool = False,
    heat_order: int = 16,
    deriv_axis: int | None = None,
    deriv_kind: str | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble a certified fixed-parameter table at complex frequency ``zeta``."""
    dim = _require_dimension(dim)
    d_axis, d_kind = _require_deriv_spec(dim, deriv_axis, deriv_kind)
    source_box_level = _require_integer(
        "source_box_level", source_box_level, minimum=0
    )
    zeta_c = _require_finite_nonzero_zeta(zeta)
    box_extent = _box_extent(root_extent, source_box_level)
    zeta_unit = zeta_c * (box_extent * box_extent)
    radial = (
        damped_kernel_radial(dim, zeta_unit)
        if d_axis is None
        else damped_kernel_deriv_radial(dim, zeta_unit)
    )
    table, cert = _assemble_windowed_unit(
        cache_path,
        dim,
        q_order,
        zeta_unit,
        radial,
        physical_zeta=zeta_c,
        source_box_level=source_box_level,
        root_extent=root_extent,
        window_theta=window_theta,
        p_star=p_star,
        smooth_quad_order=smooth_quad_order,
        max_condition=max_condition,
        force_channel_recompute=force_channel_recompute,
        heat_order=heat_order,
        result_dtype=np.complex128,
        deriv_axis=d_axis,
        deriv_kind=d_kind,
    )
    cert.update(
        kernel_type="Damped", zeta_phase_fraction=float(np.angle(zeta_c) / np.pi)
    )
    return table, cert
