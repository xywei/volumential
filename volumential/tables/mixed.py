# SPDX-License-Identifier: MIT
"""Distributional mixed source/target derivatives of 2D and 3D kernels."""

from __future__ import annotations

import tempfile
from math import pi
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.tables.table import (
    EXTERNAL_TABLE_BUILD_METHOD,
    DuffyBuildConfig,
    NearFieldInteractionTable,
)


def _require_sumpy_kernel() -> Any:
    try:
        import sumpy.kernel as sknl
    except ImportError as exc:
        raise ImportError(
            "Install volumential[bie] (or volumential[inducer]) for symbolic "
            "mixed-derivative table support (optional dependency 'sumpy' is "
            "not installed)."
        ) from exc
    return sknl


def _is_screened_mixed(k):
    sknl = _require_sumpy_kernel()
    src_cls = (sknl.AxisSourceDerivative, sknl.DirectionalSourceDerivative)
    base_cls = (sknl.HelmholtzKernel, sknl.YukawaKernel)
    return (
        isinstance(k, sknl.AxisTargetDerivative)
        and k.dim in (2, 3)
        and isinstance(k.inner_kernel, src_cls)
        and isinstance(k.inner_kernel.inner_kernel, base_cls)
    )


def _param_name(base):
    sknl = _require_sumpy_kernel()
    return (
        base.helmholtz_k_name
        if isinstance(base, sknl.HelmholtzKernel)
        else base.yukawa_lambda_name
    )


def _radial_factor(dim: int, kind: str, p: float = 0.0, *, sub_lap: bool = False):
    if dim not in (2, 3):
        raise ValueError(f"mixed derivative tables need dim in (2, 3), got {dim!r}")
    if kind in ("laplace", "biharmonic"):
        return {
            ("laplace", 2): lambda r: -1.0 / (2.0 * pi * r * r),
            ("laplace", 3): lambda r: -1.0 / (4.0 * pi * r**3),
            ("biharmonic", 2): lambda r: (2.0 * np.log(r) + 1.0) / (8.0 * pi),
            ("biharmonic", 3): lambda r: -1.0 / (8.0 * pi * r),
        }[(kind, dim)]
    from scipy.special import hankel1, k1

    helm = kind == "helmholtz"
    if dim == 2:
        base = (
            (lambda r: -0.25j * p * hankel1(1, p * r) / r)
            if helm
            else (lambda r: -p * k1(p * r) / (2.0 * pi * r))
        )
        return (lambda r: base(r) + 1.0 / (2.0 * pi * r * r)) if sub_lap else base
    alpha: complex | float = 1j * p if helm else -p
    if not sub_lap:
        return lambda r: -(1.0 - alpha * r) * np.exp(alpha * r) / (4.0 * pi * r**3)

    def _sub3(r):
        z = alpha * r
        ser = z * z * (-0.5 - z / 3.0 - z * z / 8.0 - z**3 / 30.0)
        return -np.where(np.abs(z) < 1e-3, ser, (1.0 - z) * np.expm1(z) - z) / (
            4.0 * pi * r**3
        )

    return _sub3


def _boundary_converged(
    nodes, bary, extent, targets, dim, target_axis, direction, radial_factor,
    dtype, tol,
):
    q = len(nodes)
    total = np.zeros((len(targets), q**dim), dtype=dtype)
    base_order = max(12, 2 * q)

    def _face(tgts, axis, face, scale, order):
        pts, wts = np.polynomial.legendre.leggauss(order)
        coords, wts = 0.5 * extent * (pts + 1.0), 0.5 * extent * wts
        bmat = (
            evaluate_lagrange_basis_1d_all(nodes, coords, weights=bary)
            if q > 1 else np.ones((1, order))
        )
        bw = np.ascontiguousarray(bmat * wts[None, :], dtype=np.float64)
        fixed = (
            evaluate_lagrange_basis_1d_all(nodes, np.array([face]), weights=bary)[
                :, 0
            ]
            if q > 1 else np.ones(1)
        )
        n_face = order ** (dim - 1)
        f_pts = np.empty((n_face, dim), dtype=np.float64)
        f_pts[:, axis] = face
        t_axes = [ax for ax in range(dim) if ax != axis]
        grids = np.meshgrid(*([coords] * (dim - 1)), indexing="ij")
        for t_ax, grid in zip(t_axes, grids, strict=True):
            f_pts[:, t_ax] = grid.ravel()
        fv = fixed.reshape((1,) + (1,) * axis + (q,) + (1,) * (dim - 1 - axis))
        chunk = max(1, min(256, 200_000 // max(1, n_face)))
        res = np.empty((len(tgts), q**dim), dtype=dtype)
        for lo in range(0, len(tgts), chunk):
            sl = slice(lo, lo + chunk)
            bc, d = len(tgts[sl]), tgts[sl, None, :] - f_pts[None, :, :]
            rf = radial_factor(np.linalg.norm(d, axis=2))
            acc = (scale * d[:, :, target_axis] * rf).reshape(
                (bc, *([order] * (dim - 1)))
            )
            for _ in range(dim - 1):
                acc = np.tensordot(acc, bw, axes=([1], [1]))
            res[sl] = (np.expand_dims(acc, axis=1 + axis) * fv).reshape(bc, q**dim)
        return res

    for axis, comp in enumerate(direction):
        if comp == 0.0:
            continue
        for face, normal in ((0.0, -1.0), (extent, 1.0)):
            order, scale = base_order, normal * float(comp)
            fval = _face(targets, axis, face, scale, order)
            active = np.arange(len(targets), dtype=np.int64)
            for _ in range(8):
                order *= 2
                ref = _face(targets[active], axis, face, scale, order)
                err = np.max(np.abs(ref - fval[active]), axis=1)
                fval[active] = ref
                thr = tol * (1.0 + np.max(np.abs(ref), axis=1))
                if (active := active[err > thr]).size == 0:
                    break
            else:
                raise ValueError(
                    "mixed derivative face integration failed to converge"
                )
            total += fval
    return total


def _mixed_homogeneous(gt, bih, src_ax, src_dir, dir_name, tol):
    sknl = _require_sumpy_kernel()
    cls, lbl, kind = (
        (sknl.BiharmonicKernel, "Biharmonic", "biharmonic")
        if bih else (sknl.LaplaceKernel, "Laplace", "laplace")
    )
    if (
        gt.dim not in (2, 3)
        or not isinstance(first := gt.integral_knl, sknl.AxisTargetDerivative)
        or not isinstance(first.inner_kernel, cls)
    ):
        raise ValueError(f"built 2D/3D first target-derivative {lbl} table required")
    return _mixed_table(
        gt, src_ax, src_dir, dir_name, tol, _radial_factor(int(gt.dim), kind)
    )


def mixed_laplace_table(
    gradient_table, source_axis=None, *, source_direction=None,
    direction_name="direction", boundary_tolerance=2e-13,
):
    """Assemble a 2D or 3D mixed Laplace table from a first-derivative table."""
    return _mixed_homogeneous(
        gradient_table, False, source_axis, source_direction,
        direction_name, boundary_tolerance,
    )


def mixed_biharmonic_table(
    gradient_table, source_axis=None, *, source_direction=None,
    direction_name="direction", boundary_tolerance=2e-13,
):
    """Assemble a 2D or 3D mixed Biharmonic table from a first-derivative table."""
    return _mixed_homogeneous(
        gradient_table, True, source_axis, source_direction,
        direction_name, boundary_tolerance,
    )


def _build_first_deriv(queue, dim, base, target_axis, q, extent, dtype, params, cfg):
    sknl = _require_sumpy_kernel()
    knl = sknl.AxisTargetDerivative(int(target_axis), base)
    if cfg is None and isinstance(base, sknl.LaplaceKernel):
        from volumential.tables.identity import (
            build_identity_table,
            max_identity_order,
        )

        kname = f"Laplace-D{'xyz'[target_axis]}"
        if q <= max_identity_order(dim, kname):
            return build_identity_table(
                dim, kname, q, source_box_level=0, root_extent=float(extent)
            )[0]
    if cfg is None and isinstance(base, (sknl.HelmholtzKernel, sknl.YukawaKernel)):
        from volumential.tables.windowed_rke import (
            build_windowed_table,
            find_windowed_table,
        )

        spec = find_windowed_table(knl, params[_param_name(base)])
        if spec is not None and spec.limit_exceeded(q, extent) is None:
            with tempfile.TemporaryDirectory() as tmp:
                return build_windowed_table(
                    Path(tmp) / "mixed_rke.sqlite", spec, q, kernel=knl,
                    source_box_level=0, root_extent=float(extent),
                )[0]
    tbl = NearFieldInteractionTable(
        q, dim=dim, dtype=dtype, source_box_extent=extent,
        sumpy_kernel=knl, derive_kernel_func=False, progress_bar=False,
    )
    tbl.build_table(
        queue=queue,
        build_config=DuffyBuildConfig() if cfg is None else cfg,
        **params,
    )
    return tbl


def build_mixed_screened_table(
    queue, kernel, target_axis, q, extent, parameter, *, source_axis=None,
    source_direction=None, direction_name="direction", split=False,
    boundary_tolerance=2e-13, build_config=None, laplace_mixed=None,
):
    """Build a physical-size 2D or 3D mixed table for a positive real parameter."""
    sknl = _require_sumpy_kernel()
    if kernel.dim not in (2, 3) or not isinstance(
        kernel, (sknl.HelmholtzKernel, sknl.YukawaKernel)
    ):
        raise ValueError("expected a 2D or 3D Helmholtz or Yukawa kernel")
    dim = int(kernel.dim)
    bad_p = (
        not np.isscalar(parameter)
        or not np.isrealobj(np.asarray(parameter))
        or not np.isfinite(np.asarray(parameter))
        or float(np.asarray(parameter)) <= 0
    )
    for bad, msg in (
        (bad_p, "parameter must be finite, real and positive"),
        (
            not isinstance(target_axis, Integral) or target_axis not in range(dim),
            f"target_axis must be in 0..{dim - 1}",
        ),
        (not np.isfinite(extent) or extent <= 0, "extent must be finite/positive"),
        (laplace_mixed is not None and not split, "laplace_mixed requires split"),
    ):
        if bad:
            raise ValueError(msg)
    helm = isinstance(kernel, sknl.HelmholtzKernel)
    kind, dtype, name = (
        ("helmholtz" if helm else "yukawa"),
        (np.complex128 if helm else np.float64),
        _param_name(kernel),
    )
    p_val = float(np.asarray(parameter))
    first = _build_first_deriv(
        queue, dim, kernel, target_axis, q, extent, dtype,
        {name: p_val}, build_config,
    )
    args = (source_axis, source_direction, direction_name, boundary_tolerance)
    if not split:
        table = _mixed_table(first, *args, _radial_factor(dim, kind, p_val))
    else:
        lap = _build_first_deriv(
            queue, dim, sknl.LaplaceKernel(dim), target_axis, q, extent,
            np.float64, {}, build_config,
        )
        if laplace_mixed is None:
            sing = mixed_laplace_table(
                lap, source_axis, source_direction=source_direction,
                direction_name=direction_name,
                boundary_tolerance=boundary_tolerance,
            )
        else:
            lk = sknl.LaplaceKernel(dim)
            src = (
                sknl.AxisSourceDerivative(source_axis, lk)
                if source_axis is not None
                else sknl.DirectionalSourceDerivative(lk, direction_name)
            )
            exp_k = sknl.AxisTargetDerivative(target_axis, src)
            lm = laplace_mixed
            if (
                not lm.is_built or lm.dim != dim or lm.quad_order != q
                or lm.integral_knl != exp_k
                or not np.allclose(
                    lm.q_points / lm.source_box_extent, lap.q_points / extent
                )
            ):
                raise ValueError(
                    "expected matching regularized Laplace mixed table on same grid"
                )
            if source_direction is not None and (
                lm.symmetry_source_direction is None
                or not np.allclose(lm.symmetry_source_direction, source_direction)
            ):
                raise ValueError(
                    "Laplace mixed table must use the same fixed source direction"
                )
            sing = lm
        rf = _radial_factor(dim, kind, p_val, sub_lap=True)
        table = _mixed_table(first, *args, rf, subtract_gradient=lap)
        rids = table.reduced_entry_ids
        assert rids is not None
        if (
            sing.table_data_is_symmetry_reduced
            and sing.reduced_entry_ids is not None
            and np.array_equal(sing.reduced_entry_ids, rids)
        ):
            lv = sing.data
        else:
            full = (
                sing.reconstruct_full_table_from_symmetry()
                if sing.table_data_is_symmetry_reduced else sing.data
            )
            lv = full[rids]
        table.set_reduced_table_data(rids, table.data + lv)
    setattr(table, name, parameter)
    return table


def validate_screened_mixed_tables(
    tables_by_name, parameters, tree, traversal, queue, source_kwargs
):
    """Check physical level coverage and direction of regularized screened inputs."""
    sknl = _require_sumpy_kernel()
    from volumential.kernels.symmetry import _extract_symmetry_source_direction

    extents = None
    for tables in tables_by_name.values():
        first = getattr(tables[0], "integral_knl", None)
        if first is None or not _is_screened_mixed(first):
            continue
        name = _param_name(first.get_base_kernel())
        parameter = parameters[name]
        if extents is None:
            levs = tree.box_levels.get(queue)[traversal.source_boxes.get(queue)]
            extents = tree.root_extent * 0.5 ** np.unique(levs).astype(int)
        widths = [t.source_box_extent for t in tables]
        if any(
            not np.any(np.isclose(widths, e, rtol=1e-12, atol=0)) for e in extents
        ):
            raise ValueError(
                "screened mixed tables must cover every physical source box width"
            )
        direction = _extract_symmetry_source_direction(first, source_kwargs, queue)
        for tbl in tables:
            if hasattr(tbl, name) and getattr(tbl, name) != parameter:
                raise ValueError(
                    f"screened mixed table parameter {name} differs from FMM param"
                )
            if isinstance(first.inner_kernel, sknl.DirectionalSourceDerivative) and (
                direction is None
                or tbl.symmetry_source_direction is None
                or not np.allclose(tbl.symmetry_source_direction, direction)
            ):
                raise ValueError(
                    "screened mixed table must use the same fixed source direction"
                )


def _full_data(tbl):
    return (
        tbl.reconstruct_full_table_from_symmetry()
        if tbl.table_data_is_symmetry_reduced else tbl.data
    )


def _mixed_table(
    gradient_table, source_axis, source_direction, direction_name,
    boundary_tolerance, radial_factor, subtract_gradient=None,
):
    sknl = _require_sumpy_kernel()
    first = gradient_table.integral_knl
    if not gradient_table.is_built or gradient_table.dim not in (2, 3):
        raise ValueError(
            "a built 2D or 3D first target-derivative table is required"
        )
    dim = int(gradient_table.dim)
    if (
        (source_axis is None) == (source_direction is None)
        or not np.isfinite(boundary_tolerance)
        or boundary_tolerance <= 0
    ):
        raise ValueError(
            "supply one source_axis/source_direction and positive boundary_tolerance"
        )
    if source_axis is None:
        direction = np.asarray(source_direction, dtype=np.float64)
        if direction.shape != (dim,) or not np.all(np.isfinite(direction)):
            raise ValueError(f"source_direction needs {dim} finite components")
        source = sknl.DirectionalSourceDerivative(first.inner_kernel, direction_name)
    else:
        if not isinstance(source_axis, Integral) or source_axis not in range(dim):
            raise ValueError(f"source_axis must be in 0..{dim - 1} in {dim}D")
        direction = np.eye(dim, dtype=np.float64)[source_axis]
        source = sknl.AxisSourceDerivative(source_axis, first.inner_kernel)
    q = int(gradient_table.quad_order)
    extent = float(gradient_table.source_box_extent)
    table = NearFieldInteractionTable(
        q, dim=dim, dtype=gradient_table.dtype, source_box_extent=extent,
        sumpy_kernel=sknl.AxisTargetDerivative(first.axis, source),
        derive_kernel_func=False, precomputed_q_points=gradient_table.q_points,
        symmetry_source_direction=source_direction, progress_bar=False,
    )
    nodes = gradient_table.q_points.reshape(q, -1, dim)[:, 0, 0]
    expected = np.stack(
        np.meshgrid(*([nodes] * dim), indexing="ij"), axis=-1
    ).reshape(-1, dim)
    tol_g = 8 * np.finfo(nodes.dtype).eps * extent
    if not np.allclose(
        gradient_table.q_points, expected, rtol=0, atol=tol_g
    ) or not np.all((nodes > 0) & (nodes < extent)):
        raise ValueError("expected an interior tensor grid in Cartesian order")
    bary = barycentric_lagrange_weights(nodes) if q > 1 else np.ones(1)
    deriv = np.zeros((q, q), dtype=np.float64)
    if q > 1:
        diffs = nodes[:, None] - nodes[None, :]
        np.fill_diagonal(diffs, 1.0)
        deriv = bary[None, :] / (bary[:, None] * diffs)
        np.fill_diagonal(deriv, 0.0)
        np.fill_diagonal(deriv, -deriv.sum(axis=1))
    ids = np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
    n_q, n_pairs = int(table.n_q_points), int(table.n_pairs)
    cases, rem = np.divmod(ids, n_pairs)
    smodes, tpts = np.divmod(rem, n_q)
    uniq_ct, ct_inv = np.unique(cases * n_q + tpts, return_inverse=True)
    u_cases, u_tpts = np.divmod(uniq_ct, n_q)
    targets = np.asarray(
        [
            table.find_target_point(int(t), int(c))
            for c, t in zip(u_cases, u_tpts, strict=True)
        ],
        dtype=np.float64,
    )
    bnd = _boundary_converged(
        nodes, bary, extent, targets, dim, first.axis, direction,
        radial_factor, table.dtype, boundary_tolerance,
    )
    fdata = _full_data(gradient_table) - (
        0.0 if subtract_gradient is None else _full_data(subtract_gradient)
    )
    g_nd = fdata.reshape(table.n_cases, n_q, n_q)[u_cases, :, u_tpts].reshape(
        (len(u_cases), *([q] * dim))
    )
    interior, deriv_t = np.zeros_like(g_nd), np.ascontiguousarray(deriv.T)
    for ax in range(dim):
        if (comp := float(direction[ax])) != 0.0:
            d_ax = np.tensordot(deriv_t, g_nd, axes=([1], [1 + ax]))
            interior += comp * np.moveaxis(d_ax, 0, 1 + ax)
    vals = (bnd - interior.reshape(len(u_cases), q**dim))[ct_inv, smodes]
    table.set_reduced_table_data(ids, vals)
    table.mode_normalizers[:] = gradient_table.mode_normalizers
    table.is_built, table.build_method = True, EXTERNAL_TABLE_BUILD_METHOD
    return table


def assemble_mixed_screened_tables_for_wrangler(
    wrangler, source_extra_kwargs, parameters
):
    """Assemble physical 2D/3D mixed screened tables from Laplace base tables."""
    sknl = _require_sumpy_kernel()
    from volumential.kernels.symmetry import _extract_symmetry_source_direction

    outputs = wrangler.tree_indep.target_kernels
    all_lap_proxy = all(
        _is_screened_mixed(k)
        and getattr(wrangler.near_field_table[repr(k)][0], "integral_knl", None)
        == k.replace_base_kernel(sknl.LaplaceKernel(k.dim))
        for k in outputs
    )
    if not all_lap_proxy:
        for k in outputs:
            base = k.get_base_kernel() if hasattr(k, "get_base_kernel") else k
            if isinstance(base, (sknl.HelmholtzKernel, sknl.YukawaKernel)):
                for tbl in wrangler.near_field_table.get(repr(k), ()):
                    tknl = getattr(tbl, "integral_knl", None)
                    tbase = (
                        tknl.get_base_kernel()
                        if tknl is not None and hasattr(tknl, "get_base_kernel")
                        else tknl
                    )
                    if isinstance(tbase, sknl.LaplaceKernel) or getattr(
                        tbl, "kernel_type", None
                    ) in ("log", "inv_power"):
                        raise ValueError(
                            f"Laplace proxy near-field table cannot be used for "
                            f"{base!r}; supply physical per-level screened tables "
                            "(e.g. via volumential.tables.windowed_rke."
                            "assemble_windowed_parameterized_table)."
                        )
        return None
    q_cl = wrangler.queue
    levels = wrangler.tree.box_levels.get(q_cl)[
        wrangler.traversal.source_boxes.get(q_cl)
    ]
    tables = {}
    for k in outputs:
        base, src = k.get_base_kernel(), k.inner_kernel
        if isinstance(src, sknl.AxisSourceDerivative):
            kw: dict[str, Any] = {"source_axis": src.axis}
        elif (
            direction := _extract_symmetry_source_direction(
                k, source_extra_kwargs, q_cl
            )
        ) is None:
            raise ValueError(
                f"mixed split table requires fixed direction {src.dir_vec_name!r}"
            )
        else:
            kw = {"source_direction": direction, "direction_name": src.dir_vec_name}
        rext = float(wrangler.tree.root_extent)
        lap_m = wrangler.near_field_table[repr(k)][0]
        tables[repr(k)] = [
            build_mixed_screened_table(
                q_cl, base, k.axis, wrangler.quad_order, rext * 0.5**lev,
                parameters[_param_name(base)], split=True, laplace_mixed=lap_m, **kw,
            )
            for lev in range(int(levels.min()), int(levels.max()) + 1)
        ]
    return tables


__all__ = [
    "assemble_mixed_screened_tables_for_wrangler",
    "build_mixed_screened_table",
    "mixed_biharmonic_table",
    "mixed_laplace_table",
    "validate_screened_mixed_tables",
]
