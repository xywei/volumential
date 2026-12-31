# SPDX-License-Identifier: MIT
"""Fast pure-host 3D scattered-point FMM solver and entry points."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import replace
from typing import Any

import numpy as np

from volumential.fmm.fast_native_fmm import _loopty_ops as _lops, _types as _ft
from volumential.fmm.fast_native_fmm._host_hierarchy import _PureHostExpM2LHierarchy


class FastNativePointFMM:
    """End-to-end compiled C99/OpenMP List-1 P2P + native-C ExpM2L 3D point FMM."""

    def __init__(
        self, sources: np.ndarray,
        config: _ft.FastNativePointFMMConfig | None = None, **overrides: Any,
    ) -> None:
        """Build the SoA octree and pure-host native-C ExpM2L far-field plan."""
        cfg = _ft._override_config(
            _ft.FastNativePointFMMConfig() if config is None else config, **overrides
        )
        knl, kap, norm, scale = _ft._validate_kernel_args(
            cfg.kernel, cfg.kappa, cfg.normalization
        )
        self.config = replace(
            cfg, kernel=knl, kappa=kap, tol=float(cfg.tol),
            normalization=norm, use_merge_shift=bool(cfg.use_merge_shift),
        )
        self.kernel, self.kappa, self.normalization = knl, kap, norm
        self._near_scale = scale
        self._far_scale = 1.0 if norm == "green" else _ft._FOUR_PI
        self._eval_lock = threading.Lock()
        self.last_timing: _ft.FastNativePointFMMTiming | None = None
        t0 = time.perf_counter()
        x_in, y_in, z_in, n = _ft._normalize_points_3d(
            sources, points_layout=self.config.points_layout
        )
        self.n_points: int = n
        if n == 0:
            self.level, self.nb, self.n_leaves, self.order = 0, 1, 0, 0
            self.root_origin, self.root_extent = np.zeros(3, dtype=np.float64), 1.0
            self._hierarchy: _PureHostExpM2LHierarchy | None = None
            self.setup_time_s = time.perf_counter() - t0
            return

        mins = np.array([float(x_in.min()), float(y_in.min()), float(z_in.min())])
        maxs = np.array([float(x_in.max()), float(y_in.max()), float(z_in.max())])
        extent = (float(np.max(maxs - mins)) or 1.0) * (1.0 + 2.0e-6)
        origin = 0.5 * (mins + maxs) - 0.5 * extent
        self.root_origin, self.root_extent = _ft._c(origin), float(extent)
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        lev = (
            _ft._select_point_fmm_level(
                n, kernel=knl, tol=self.config.tol,
                order=self.config.order, max_leaf_size=self.config.max_leaf_size,
            )
            if self.config.level is None else int(self.config.level)
        )
        if not 0 <= lev <= 7:
            raise ValueError(f"level must be in [0, 7], got {lev!r}")
        self.level, self.nb = lev, 1 << lev
        nb = self.nb
        (
            _, cell_starts, self._perm, self._inv_perm,
            self._x_soa, self._y_soa, self._z_soa,
        ) = _lops._run_octree_bin_and_reorder_loopty(
            x_in, y_in, z_in, ox, oy, oz, float(nb) / extent, nb
        )
        nonempty = np.flatnonzero(np.diff(cell_starts) > 0).astype(np.int32)
        self.n_leaves: int = int(nonempty.size)
        cell_to_leaf = np.full(nb**3, -1, dtype=np.int32)
        cell_to_leaf[nonempty] = np.arange(self.n_leaves, dtype=np.int32)
        leaf_starts = np.empty(self.n_leaves + 1, dtype=np.int32)
        leaf_starts[:-1], leaf_starts[-1] = cell_starts[nonempty], n
        iz, rem = nonempty % nb, nonempty // nb
        iy, ix = rem % nb, rem // nb
        lix, liy, liz = (_ft._c(a, np.int32) for a in (ix, iy, iz))
        self._leaf_coords = _ft._c(np.column_stack((ix, iy, iz)), np.int64)
        self._box_extent = extent / float(nb)
        lcx, lcy, lcz = (
            _ft._c(o0 + (idx.astype(np.float64) + 0.5) * self._box_extent)
            for o0, idx in ((ox, ix), (oy, iy), (oz, iz))
        )
        self._p2p_tiles = _lops._build_leaf_p2p_tiles(
            n, self.n_leaves, nb, leaf_starts, cell_to_leaf,
            lix, liy, liz, self._x_soa, self._y_soa, self._z_soa,
        )
        from volumential.fmm import _fast_native_kernels as _fnk

        self._p2p_n_sq = (
            _fnk.select_yukawa_squaring_steps(
                kap * 2.0 * math.sqrt(3.0) * self._box_extent
            )
            if knl == "yukawa" else 0
        )
        if lev >= 2:
            max_kb = kap * extent * (0.5 ** min(2, lev))
            p_res = (
                _ft._select_point_fmm_order(self.config.tol, kappa_b=max_kb)
                if self.config.order is None else int(self.config.order)
            )
            self._hierarchy = _PureHostExpM2LHierarchy(
                self._leaf_coords, level=lev, root_extent=extent, kernel=knl,
                kappa=kap, tol=self.config.tol, order=p_res,
                precision=self.config.precision,
                precision_policy=self.config.precision_policy,
                use_merge_shift=self.config.use_merge_shift,
                m2m_mode=self.config.m2m_mode,
            )
            self.order: int = self._hierarchy.order
            a_m, b_m, sec_s, cos_i, sin_i = _fnk.schmidt_2d_tables(self.order)
            miller_c = _fnk.miller_cf_coefficients(_fnk.compute_miller_start(
                self.order, kap * 0.5 * math.sqrt(3.0) * self._box_extent
            ))
            self._sh_kw: dict[str, Any] = {
                "is_yukawa": knl == "yukawa", "inv_b": 1.0 / self._box_extent,
                "kappa": kap, "leaf_starts": _ft._ro(leaf_starts), "cx": lcx,
                "cy": lcy, "cz": lcz, "x_soa": self._x_soa, "y_soa": self._y_soa,
                "z_soa": self._z_soa, "a_mat": a_m, "b_mat": b_m,
                "sec_shift": sec_s, "miller_c": miller_c,
                "sh_cos_idx": cos_i, "sh_sin_idx": sin_i,
            }
        else:
            self._hierarchy, self.order, self._sh_kw = None, 0, {}
        self.setup_time_s: float = time.perf_counter() - t0

    def _validate_charges(self, charges: np.ndarray) -> np.ndarray:
        """Return contiguous FP64 charges after validating length."""
        q_in = _ft._c(charges)
        if q_in.ndim != 1 or q_in.size != self.n_points:
            raise ValueError(f"charges must be ({self.n_points},), got {q_in.shape}")
        return q_in

    def evaluate(
        self, charges: np.ndarray, *, include_near: bool = True,
        include_far: bool = True, timing_data: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Evaluate the 3D point potential for *charges* in input point order."""
        q_in = self._validate_charges(charges)
        if self.n_points == 0:
            return np.empty(0, dtype=np.float64)
        with self._eval_lock:
            t_total0 = time.perf_counter()
            t0 = time.perf_counter()
            q_soa = _ft._c(q_in[self._perm])
            t_reorder = time.perf_counter() - t0
            u_near, t_near = np.zeros(self.n_points, dtype=np.float64), 0.0
            if include_near:
                t0 = time.perf_counter()
                u_near = _lops._run_p2p_list1_loopty(
                    *self._p2p_tiles, q_soa, kernel=self.kernel, kappa=self.kappa,
                    n_sq=self._p2p_n_sq, scale=self._near_scale, ws_owner=self,
                )
                t_near = time.perf_counter() - t0
            t_p2m = t_m2m = t_m2l = t_l2l = t_l2p = 0.0
            u_far: np.ndarray | None = None
            if include_far and self._hierarchy is not None:
                w_dt = self._hierarchy.work_dtype
                q_max, q_scale = _ft._scale_for_work_dtype(q_soa, w_dt, "charges")
                if q_max == 0.0:
                    u_far = np.zeros(self.n_points, dtype=np.float64)
                else:
                    q_p2m = _ft._c(q_soa / q_scale) if q_scale != 1.0 else q_soa
                    t0 = time.perf_counter()
                    leaf_mp = np.empty(
                        (self.n_leaves, (self.order + 1) ** 2), dtype=np.float64
                    )
                    _lops._run_schmidt_loopty(
                        "p2m", q_soa=q_p2m, mp_out=leaf_mp, **self._sh_kw
                    )
                    t_p2m = time.perf_counter() - t0
                    mp_scale = 1.0
                    if w_dt != np.dtype(np.float64):
                        mp_max = float(np.max(np.abs(leaf_mp)))
                        if not math.isfinite(mp_max):
                            raise OverflowError("multipoles overflowed FP64")
                        if mp_max > 0.0:
                            mp_scale = mp_max
                            leaf_mp /= mp_scale
                    leaf_loc, t_m2m, t_m2l, t_l2l = (
                        self._hierarchy.run_m2m_m2l_l2l(leaf_mp)
                    )
                    t0 = time.perf_counter()
                    u_far = np.empty(self.n_points, dtype=np.float64)
                    _lops._run_schmidt_loopty(
                        "l2p", loc_in=_ft._c(leaf_loc), u_out=u_far, **self._sh_kw
                    )
                    t_l2p = time.perf_counter() - t0
                    for factor in (mp_scale, q_scale, self._far_scale):
                        if factor != 1.0:
                            u_far *= factor
            t0 = time.perf_counter()
            u_out = _ft._c((u_near + u_far if u_far is not None else u_near)[
                self._inv_perm
            ])
            t_reorder += time.perf_counter() - t0
            self.last_timing = _ft.FastNativePointFMMTiming(
                tree_setup_s=self.setup_time_s, near_field_s=t_near,
                far_field_s=t_p2m + t_m2m + t_m2l + t_l2l + t_l2p,
                p2m_s=t_p2m, m2m_s=t_m2m, m2l_s=t_m2l, l2l_s=t_l2l, l2p_s=t_l2p,
                reorder_s=t_reorder, total_s=time.perf_counter() - t_total0,
            )
            if timing_data is not None:
                timing_data.update(self.last_timing.to_dict())
            return u_out

    def evaluate_direct(
        self, charges: np.ndarray, target_indices: np.ndarray | None = None
    ) -> np.ndarray:
        """Evaluate exact C99/OpenMP direct summation for verification."""
        q_in = self._validate_charges(charges)
        if self.n_points == 0:
            return np.empty(0, dtype=np.float64)
        q_soa = _ft._c(q_in[self._perm])
        kw = {
            "is_yukawa": self.kernel == "yukawa",
            "kappa": self.kappa, "scale": self._near_scale,
        }
        if target_indices is None:
            out = _lops._run_direct_eval_loopty(
                self._x_soa, self._y_soa, self._z_soa, q_soa,
                self._x_soa, self._y_soa, self._z_soa, **kw,
            )
            return _ft._c(out[self._inv_perm])
        t_in = _ft._c(target_indices, np.int64)
        if t_in.size and (int(t_in.min()) < 0 or int(t_in.max()) >= self.n_points):
            raise IndexError("target_indices out of range [0, N)")
        t_s = _ft._c(self._inv_perm[t_in], np.int64)
        src = (self._x_soa, self._y_soa, self._z_soa)
        tx, ty, tz = (_ft._c(c[t_s]) for c in src)
        return _lops._run_direct_eval_loopty(*src, q_soa, tx, ty, tz, **kw)


def make_fast_native_point_fmm(
    sources: np.ndarray, **kwargs: Any
) -> FastNativePointFMM:
    """Factory creating a reusable :class:`FastNativePointFMM` instance."""
    return FastNativePointFMM(sources, **kwargs)


def fast_native_point_fmm(
    sources: np.ndarray, charges: np.ndarray, *,
    timing_data: dict[str, float] | None = None, **kwargs: Any,
) -> np.ndarray:
    """One-shot 3D Laplace or Yukawa point sum via :class:`FastNativePointFMM`."""
    return FastNativePointFMM(sources, **kwargs).evaluate(
        charges, timing_data=timing_data
    )
