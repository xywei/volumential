# SPDX-License-Identifier: MIT
"""Fast pure-host 3D uniform-grid volume FMM solver and near-field resolution."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.host import single_thread_blas
from volumential._runtime.native_c_backend import SolverCalls
from volumential.fmm import (
    list1_fold as _l1f,
    near_field_manager as _nfm,
    near_field_selection as _nfs,
)
from volumential.fmm.fast_native_fmm import _loopty_ops as _lops, _types as _ft
from volumential.fmm.fast_native_fmm._host_hierarchy import _PureHostExpM2LHierarchy
from volumential.fmm.list1_factored_table import FactoringMode, List1FactoredTable
from volumential.fmm.list1_sog_table import List1SOGTable


def clear_fast_native_volume_table_cache() -> None:
    """Clear the in-memory cache of near-field tables of uniform grids."""
    _nfm.clear_near_field_cache()


def _mesh3d_cols(axis_1d: np.ndarray, dtype: Any) -> np.ndarray:
    """Return lexicographic ``(M^3, 3)`` tensor-product coordinates."""
    gx, gy, gz = np.meshgrid(axis_1d, axis_1d, axis_1d, indexing="ij")
    return _ft._c(np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())), dtype)


def _resolve_uniform_near_field(
    *, near_field: _nfs.NearFieldOption, factoring_mode: FactoringMode | None,
    list1_fold: _l1f.List1Fold, density: _nfs.DensityKind, quad_order: int,
    n_boxes: int, kernel: _ft.FastKernelKind, tol: float,
    max_memory_bytes: int | None,
) -> _nfs.NearFieldChoice:
    """Combine ``near_field`` with legacy ``factoring_mode`` and ``list1_fold``."""
    requested = _nfs.validate_near_field(near_field)
    if factoring_mode not in (None, "pde_conforming", "exact_orbit"):
        raise ValueError(f"unsupported factoring_mode={factoring_mode!r}")

    def choose(method: _nfs.NearFieldOption) -> _nfs.NearFieldChoice:
        return _nfs.select_near_field_method(
            kernel, quad_order=quad_order, tol=tol, density=density,
            n_boxes=n_boxes, n_threads=_ft._openmp_threads(),
            max_memory_bytes=max_memory_bytes, solver="uniform", near_field=method,
        )

    if factoring_mode is None and list1_fold == "auto":
        return choose(requested)
    if requested == "auto":
        mode: FactoringMode = factoring_mode or (
            "pde_conforming" if density == "resolved" else "exact_orbit"
        )
        folded = _l1f.folds_uniform_grid(
            list1_fold, quad_order=quad_order, n_boxes=n_boxes
        )
        try:
            choice = choose(_ft._METHOD_OF_TABLE[mode, folded])
        except _nfs.NearFieldUnsupportedError:
            if list1_fold != "auto" or not folded:
                raise
            choice = choose(_ft._METHOD_OF_TABLE[mode, False])
        asked = [f"{k}={v!r}" for k, v in (
            ("factoring_mode", factoring_mode), ("list1_fold", list1_fold)
        ) if v not in (None, "auto")]
        return replace(
            choice, requested="auto",
            rationale=f"{choice.method!r}: {' and '.join(asked)} was given.",
            alternatives=tuple(
                replace(a, reason="the older options were given")
                if a.supported else a for a in choice.alternatives
            ),
        )
    choice = choose(requested)
    if not any(
        m == requested and factoring_mode in (None, mode)
        and (list1_fold == "auto" or list1_fold is folded)
        for (mode, folded), m in _ft._METHOD_OF_TABLE.items()
    ):
        raise ValueError(
            f"near_field={requested!r} contradicts factoring_mode="
            f"{factoring_mode!r} and list1_fold={list1_fold!r}"
        )
    return choice


class FastNativeVolumeFMM:
    """End-to-end 3D uniform-grid volume potential FMM (zero PyOpenCL/boxtree)."""

    def __init__(
        self, config: _ft.FastNativeVolumeFMMConfig | None = None, **overrides: Any
    ) -> None:
        """Initialize the 3D GL grid, the near-field table, and ExpM2L plans."""
        cfg = _ft._override_config(
            _ft.FastNativeVolumeFMMConfig() if config is None else config,
            **overrides,
        )
        eff_level, eff_q = int(cfg.level), int(cfg.quad_order)
        a_dom, b_dom = float(cfg.domain[0]), float(cfg.domain[1])
        if not 1 <= eff_level <= 6:
            raise ValueError(f"level must be in [1, 6], got {eff_level!r}")
        if eff_q < 2:
            raise ValueError(f"quad_order must be >= 2, got {eff_q!r}")
        if not (math.isfinite(a_dom) and math.isfinite(b_dom) and b_dom > a_dom):
            raise ValueError(f"domain must satisfy a < b, got {cfg.domain!r}")
        eff_fold = _l1f.validate_list1_fold(cfg.list1_fold)
        eff_density = _nfs.validate_density_kind(cfg.density)
        knl, kap, _, _ = _ft._validate_kernel_args(cfg.kernel, cfg.kappa, "green")
        self.near_field_choice: _nfs.NearFieldChoice = _resolve_uniform_near_field(
            near_field=cfg.near_field, factoring_mode=cfg.factoring_mode,
            list1_fold=eff_fold, density=eff_density, quad_order=eff_q,
            n_boxes=8**eff_level, kernel=knl, tol=float(cfg.tol),
            max_memory_bytes=cfg.near_field_max_bytes,
        )
        m_name = self.near_field_choice.method
        self.uses_folded_list1: bool = _nfs.NEAR_FIELD_REGISTRY[m_name].folded
        self.factoring_mode: FactoringMode | None = next(
            (m for (m, _), nm in _ft._METHOD_OF_TABLE.items() if nm == m_name), None
        )
        self.config = replace(
            cfg, level=eff_level, quad_order=eff_q, kernel=knl, kappa=kap,
            tol=float(cfg.tol), domain=(a_dom, b_dom), list1_fold=eff_fold,
            density=eff_density, use_merge_shift=bool(cfg.use_merge_shift),
            use_c_list1_driver=bool(cfg.use_c_list1_driver),
            use_table_cache=bool(cfg.use_table_cache),
        )
        t0 = time.perf_counter()
        self.level, self.nb, self.quad_order = eff_level, 1 << eff_level, eff_q
        self.n_q, self.n_boxes = eff_q**3, (1 << eff_level) ** 3
        self.n_dof = self.n_boxes * self.n_q
        self.kernel, self.kappa, self.domain = knl, kap, (a_dom, b_dom)
        self.root_extent = b_dom - a_dom
        self.box_extent = self.root_extent / float(self.nb)
        self._box_vol, self._solver_calls = self.box_extent**3, SolverCalls()
        xi_1d, w_1d = leggauss(eff_q)
        w_u = 0.5 * w_1d
        self._unit_pts = _mesh3d_cols(0.5 * xi_1d, np.float64)
        self._unit_weights = _ft._c(np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel())
        self._box_weights = _ft._c(self._unit_weights * self._box_vol)
        self._leaf_coords = _mesh3d_cols(np.arange(self.nb), np.int64)
        self.near_field_manager = _nfm.NearFieldManager(
            eff_q, kernel="laplace" if knl == "laplace" else "yukawa", kappa=kap,
            box_extent=self.box_extent, tol=self.config.tol,
            use_cache=self.config.use_table_cache,
        )
        near_table = self.near_field_manager.get(m_name)
        self._list1_scale: float = near_table.scale
        self.sog_table: List1SOGTable | None = None
        self.list1_table: List1FactoredTable | None = None
        if isinstance(near_table.table, List1SOGTable):
            self.sog_table = near_table.table
        else:
            self.list1_table = near_table.table
            self._pack_factored_list1(near_table.table)
        if eff_level >= 2:
            self._hierarchy: _PureHostExpM2LHierarchy | None = (
                _PureHostExpM2LHierarchy(
                    self._leaf_coords, level=eff_level,
                    root_extent=self.root_extent, kernel=knl, kappa=kap,
                    tol=self.config.tol, order=self.config.order,
                    precision=self.config.precision,
                    precision_policy=self.config.precision_policy,
                    use_merge_shift=self.config.use_merge_shift,
                    m2m_mode=self.config.m2m_mode, calls=self._solver_calls,
                )
            )
            self.order, w_dt = self._hierarchy.order, self._hierarchy.work_dtype
            from volumential.fmm.exp_m2l import eval_regular_solid_harmonics

            r_mat = eval_regular_solid_harmonics(
                self.order, self._unit_pts[:, 0], self._unit_pts[:, 1],
                self._unit_pts[:, 2], kappa_b=self.kappa * self.box_extent,
            )
            self._p2m_w_mat = _ft._c(self._unit_weights[:, None] * r_mat, w_dt)
            self._l2p_mat_t = _ft._c(r_mat.T, w_dt)
        else:
            self._hierarchy, self.order = None, 0
            self._p2m_w_mat = self._l2p_mat_t = np.empty((0, 0), dtype=np.float64)
        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: _ft.FastNativeVolumeFMMTiming | None = None

    def _pack_factored_list1(self, table: List1FactoredTable) -> None:
        """Prepare the index tables and buffers of the unfolded C driver."""
        self._src_perm_i32 = tuple(_ft._ro(p) for p in table.src_perm_gather)
        self._src_refl_f64 = tuple(_ft._c(s) for s in table._src_refl_signs)
        self._tgt_refl_f64 = tuple(_ft._c(s) for s in table._tgt_refl_signs)
        self._node_perm_i32 = {
            d: _ft._ro(p) for d, p in table._offset_node_perm.items()
        }
        self._oct_node_idx_i32 = _ft._ro(table._oct_node_idx)
        self._oct_par_signs_f64 = _ft._c(table._oct_par_signs)
        nr, f64 = (0 if self.uses_folded_list1 else self.n_boxes), np.float64
        self._l1_x_buf = np.empty((nr, table.n_src_active), dtype=f64)
        self._l1_y_tmp = np.empty((nr, table.n_tgt_modes), dtype=f64)

    def near_field_report(self) -> _nfm.NearFieldReport:
        """Return the near-field method in use, why, its memory and build time."""
        if self.sog_table is not None:
            return self.near_field_manager.report(
                self.near_field_choice, work_bytes=2 * self.n_dof * 8
            )
        return self.near_field_manager.report(self.near_field_choice, work_arrays=(
            self._src_perm_i32, self._src_refl_f64, self._tgt_refl_f64,
            self._node_perm_i32, self._oct_node_idx_i32, self._oct_par_signs_f64,
            self._l1_x_buf, self._l1_y_tmp,
        ))

    def grid_points(self) -> np.ndarray:
        """Return volume quadrature coordinates of shape ``(nb, nb, nb, q^3, 3)``."""
        h = self.box_extent
        ctrs = self.domain[0] + (self._leaf_coords.astype(np.float64) + 0.5) * h
        return _ft._c((ctrs[:, None, :] + h * self._unit_pts[None, :, :]).reshape(
            self.nb, self.nb, self.nb, self.n_q, 3
        ))

    def flat_points_and_weights(self) -> tuple[np.ndarray, np.ndarray]:
        """Return flat ``(pts_3xN, weights_N)`` in ``(nb, nb, nb, q^3)`` order."""
        return (_ft._c(self.grid_points().reshape(self.n_dof, 3).T),
                _ft._c(np.tile(self._box_weights, self.n_boxes)))

    def _apply_orbit_offsets(
        self, fl1: List1FactoredTable, src_act_2d: np.ndarray,
        target_2d: np.ndarray, *, pde_conforming: bool,
    ) -> None:
        """Apply all 26 neighbor offsets via L3-resident Loopty gather/GEMM/add."""
        nb = self.nb
        for oid, orb in enumerate(fl1.orbit_factors[:3]):
            for delta in fl1._offsets_by_orbit[oid]:
                _, _, _, perm_idx, refl_mask = fl1._offset_meta[delta]
                (tx0, tx1), (ty0, ty1), (tz0, tz1) = (
                    (max(0, d), nb + min(0, d)) for d in delta
                )
                (sx0, sx1), (sy0, sy1), (sz0, sz1) = (
                    (max(0, -d), nb + min(0, -d)) for d in delta
                )
                n_pairs = (sx1 - sx0) * (sy1 - sy0) * (sz1 - sz0)
                if n_pairs <= 0:
                    continue
                x_view = self._l1_x_buf[:n_pairs]
                _lops._run_b3_gather_loopty(
                    nb, sx0, sx1, sy0, sy1, sz0, sz1, src_act_2d,
                    self._src_perm_i32[perm_idx],
                    self._src_refl_f64[refl_mask] if refl_mask else None, x_view,
                )
                y_out = _ft._c(orb.apply(x_view))
                col_perm: np.ndarray | None = None
                col_signs: np.ndarray | None = None
                blocks = fl1._a_perm_blocks[perm_idx] if pde_conforming else None
                if not pde_conforming:
                    col_perm = self._node_perm_i32[delta]
                elif blocks is None:
                    col_signs = self._tgt_refl_f64[refl_mask] if refl_mask else None
                else:
                    if refl_mask:
                        y_out *= self._tgt_refl_f64[refl_mask][None, :]
                    y_perm = self._l1_y_tmp[:n_pairs]
                    for rows_out, cols_in, blk_t in blocks:
                        y_perm[:, rows_out] = y_out[:, cols_in] @ blk_t
                    y_out = y_perm
                _lops._run_b3_scatter_add_loopty(
                    nb, tx0, tx1, ty0, ty1, tz0, tz1,
                    y_out, col_perm, col_signs, target_2d,
                )

    def _apply_factored_list1_c(self, f_grid: np.ndarray) -> np.ndarray:
        """Apply ``self.list1_table`` with L3-resident C99/OpenMP + BLAS DGEMM."""
        fl1 = self.list1_table
        assert fl1 is not None
        nb, n_b, n_q = self.nb, self.n_boxes, self.n_q
        src_act, cheb_raw = fl1.encode_source_boxes(f_grid)
        src_c = _ft._c(src_act)
        src_2d = src_c.reshape(n_b, fl1.n_src_active)
        u_fold = (
            fl1.apply_folded_grid_modes(src_c, cheb_raw)
            if self.uses_folded_list1 else None
        )
        if fl1.config.factoring_mode == "pde_conforming":
            assert fl1._self_residual_core is not None
            assert fl1._u_oct_by_par is not None
            u_flat = _ft._c(
                fl1._self_residual_core.apply(src_c) if u_fold is None else u_fold
            ).reshape(n_b, fl1.n_tgt_modes)
            if u_fold is None:
                self._apply_orbit_offsets(fl1, src_2d, u_flat, pde_conforming=True)
            from volumential.fmm._list1_factored_kernels import loopty_matmul

            n_oct, c_flat = int(fl1._u_oct_by_par[0].shape[0]), (
                cheb_raw.reshape(n_b, n_q)
            )
            oct_all = np.zeros((8, n_b, n_oct), dtype=np.float64)
            s_oct = fl1._s_raw_oct_by_par
            s_tmp = np.empty((n_b, n_oct), dtype=np.float64) if s_oct else None
            for p in range(8):
                if (cp := fl1._tgt_par_indices[p]).size:
                    loopty_matmul(
                        u_flat[:, cp], fl1._u_oct_by_par[p].T, out=oct_all[p]
                    )
                if s_oct is not None and s_tmp is not None and (
                    cc := fl1._cheb_par_indices[p]
                ).size:
                    loopty_matmul(c_flat[:, cc], s_oct[p].T, out=s_tmp)
                    oct_all[p] += s_tmp
            out = np.empty((n_b, n_q), dtype=np.float64)
            _lops._run_octant_decode_loopty(
                oct_all, self._oct_node_idx_i32, self._oct_par_signs_f64, out
            )
            return out.reshape(nb, nb, nb, n_q)
        if u_fold is not None:
            return _ft._c(u_fold)
        assert fl1._self_weyl is not None
        out = _ft._c(fl1._self_weyl.apply(f_grid.reshape(n_b, n_q)).reshape(
            nb, nb, nb, n_q
        ))
        self._apply_orbit_offsets(
            fl1, src_2d, out.reshape(n_b, n_q), pde_conforming=False
        )
        return out

    def solve(
        self, f_grid: np.ndarray, *, include_near: bool = True,
        include_far: bool = True, timing_data: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Evaluate the 3D volume potential on uniform grid density *f_grid*."""
        arr = np.asarray(f_grid, dtype=np.float64)
        orig_shape, grid_shape = arr.shape, (self.nb, self.nb, self.nb, self.n_q)
        if arr.ndim == 1 and arr.size == self.n_dof:
            f_4d = _ft._c(arr.reshape(grid_shape))
        elif arr.shape == grid_shape:
            f_4d = _ft._c(arr)
        else:
            raise ValueError(
                f"Expected f_grid shape {grid_shape} or ({self.n_dof},), "
                f"got {arr.shape!r}"
            )
        with self._solver_calls.solving(), single_thread_blas():
            t_total0, t_near, u_near = time.perf_counter(), 0.0, None
            if include_near:
                t0 = time.perf_counter()
                if self.sog_table is not None:
                    u_near = np.asarray(self.sog_table.apply_grid(f_4d), np.float64)
                elif self.config.use_c_list1_driver:
                    u_near = self._apply_factored_list1_c(f_4d)
                else:
                    assert self.list1_table is not None
                    u_near = np.asarray(self.list1_table.apply_grid(
                        f_4d, list1_fold=self.uses_folded_list1
                    ), dtype=np.float64)
                if self._list1_scale != 1.0:
                    u_near *= self._list1_scale
                t_near = time.perf_counter() - t0
            t_p2m = t_m2m = t_m2l = t_l2l = t_l2p = 0.0
            u_far: np.ndarray | None = None
            if include_far and self._hierarchy is not None:
                w_dt = self._hierarchy.work_dtype
                f_boxes = f_4d.reshape(self.n_boxes, self.n_q)
                f_max, f_scale = _ft._scale_for_work_dtype(f_boxes, w_dt, "f_grid")
                if f_max == 0.0:
                    u_far = np.zeros(grid_shape, dtype=np.float64)
                else:
                    f_src = f_boxes / f_scale if f_scale != 1.0 else f_boxes
                    f_w = (
                        _ft._c(f_src, w_dt)
                        if (f_scale != 1.0 or w_dt != np.dtype(np.float64))
                        else f_src
                    )
                    from volumential.fmm._list1_factored_kernels import loopty_matmul

                    t0 = time.perf_counter()
                    leaf_mp = self._solver_calls.empty(
                        f"mpole {self.level}",
                        (self.n_boxes, self._p2m_w_mat.shape[1]), w_dt,
                    )
                    loopty_matmul(f_w, self._p2m_w_mat, out=leaf_mp)
                    t_p2m = time.perf_counter() - t0
                    leaf_loc, t_m2m, t_m2l, t_l2l = (
                        self._hierarchy.run_m2m_m2l_l2l(leaf_mp)
                    )
                    t0 = time.perf_counter()
                    u_f64 = np.asarray(
                        loopty_matmul(leaf_loc, self._l2p_mat_t), np.float64
                    )
                    t_l2p = time.perf_counter() - t0
                    for fac in (self._box_vol, f_scale):
                        if fac != 1.0:
                            u_f64 *= fac
                    u_far = u_f64.reshape(grid_shape)
            parts = [u for u in (u_near, u_far) if u is not None]
            u_out = (
                parts[0] + parts[1] if len(parts) == 2
                else (parts[0] if parts else np.zeros(grid_shape, dtype=np.float64))
            )
            self.last_timing = _ft.FastNativeVolumeFMMTiming(
                setup_s=self.setup_time_s, near_field_s=t_near,
                far_field_s=t_p2m + t_m2m + t_m2l + t_l2l + t_l2p,
                p2m_s=t_p2m, m2m_s=t_m2m, m2l_s=t_m2l, l2l_s=t_l2l, l2p_s=t_l2p,
                total_s=time.perf_counter() - t_total0,
            )
            if timing_data is not None:
                timing_data.update(self.last_timing.to_dict())
            return self._solver_calls.release(u_out).reshape(orig_shape)


def make_fast_native_volume_fmm(**kwargs: Any) -> FastNativeVolumeFMM:
    """Factory creating a reusable :class:`FastNativeVolumeFMM` solver."""
    return FastNativeVolumeFMM(**kwargs)
