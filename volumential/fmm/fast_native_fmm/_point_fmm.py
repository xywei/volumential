# SPDX-License-Identifier: MIT
"""Fast pure-host 3D scattered-point FMM solver and entry points."""

from __future__ import annotations

import math
import threading
import time

import numpy as np

from volumential.fmm.fast_native_fmm._host_hierarchy import _PureHostExpM2LHierarchy
from volumential.fmm.fast_native_fmm._loopty_ops import (
    _build_leaf_p2p_tiles,
    _run_direct_eval_loopty,
    _run_l2p_schmidt_loopty,
    _run_octree_bin_and_reorder_loopty,
    _run_p2m_schmidt_loopty,
    _run_p2p_list1_loopty,
)
from volumential.fmm.fast_native_fmm._types import (
    _FOUR_PI,
    FastKernelKind,
    FastNativePointFMMConfig,
    FastNativePointFMMTiming,
    KernelNormalization,
    PointsLayout,
    _normalize_points_3d,
    _select_point_fmm_level,
    _select_point_fmm_order,
    _validate_kernel_args,
)


class FastNativePointFMM:
    """End-to-end compiled C99/OpenMP List-1 P2P + native-C ExpM2L 3D point FMM.

    Evaluates 3D Laplace or Yukawa point potentials

    .. math::

        u(\\mathbf{x}_i) = \\sum_{j \\ne i} G(\\mathbf{x}_i - \\mathbf{x}_j) q_j

    directly on host memory with zero PyOpenCL context creation, zero
    ``boxtree`` overhead, and zero external C glue.
    """

    def __init__(
        self,
        sources: np.ndarray,
        config: FastNativePointFMMConfig | None = None,
        *,
        kernel: FastKernelKind | None = None,
        kappa: float | None = None,
        tol: float | None = None,
        order: int | None = None,
        normalization: KernelNormalization | None = None,
        level: int | None = None,
        max_leaf_size: int | None = None,
        precision: str | None = None,
        use_merge_shift: bool | None = None,
        m2m_mode: str | None = None,
        points_layout: PointsLayout | None = None,
    ) -> None:
        """Build the SoA octree and pure-host native-C ExpM2L far-field plan."""
        base = FastNativePointFMMConfig() if config is None else config
        eff_kernel = base.kernel if kernel is None else kernel
        eff_kappa = base.kappa if kappa is None else kappa
        eff_tol = base.tol if tol is None else float(tol)
        eff_order = base.order if order is None else order
        eff_norm = base.normalization if normalization is None else normalization
        eff_level = base.level if level is None else level
        eff_mls = base.max_leaf_size if max_leaf_size is None else max_leaf_size
        eff_prec = base.precision if precision is None else precision
        eff_ms = base.use_merge_shift if use_merge_shift is None else use_merge_shift
        eff_m2m = base.m2m_mode if m2m_mode is None else m2m_mode
        eff_layout = base.points_layout if points_layout is None else points_layout

        knl, kap, norm, scale = _validate_kernel_args(
            eff_kernel, eff_kappa, eff_norm
        )
        self.config = FastNativePointFMMConfig(
            kernel=knl,
            kappa=kap,
            tol=float(eff_tol),
            order=eff_order,
            normalization=norm,
            level=eff_level,
            max_leaf_size=eff_mls,
            precision=eff_prec,
            precision_policy=base.precision_policy,
            use_merge_shift=bool(eff_ms),
            m2m_mode=eff_m2m,
            points_layout=eff_layout,
        )
        self.kernel: FastKernelKind = knl
        self.kappa: float = kap
        self.normalization: KernelNormalization = norm
        self._near_scale: float = scale
        self._far_scale: float = 1.0 if norm == "green" else _FOUR_PI
        self._eval_lock = threading.Lock()

        t0 = time.perf_counter()
        x_in, y_in, z_in, n = _normalize_points_3d(
            sources, points_layout=eff_layout
        )
        self.n_points: int = n
        self.last_timing: FastNativePointFMMTiming | None = None

        if n == 0:
            self.level = 0
            self.nb = 1
            self.n_leaves = 0
            self.root_origin = np.zeros(3, dtype=np.float64)
            self.root_extent = 1.0
            self.order = 0
            self._hierarchy: _PureHostExpM2LHierarchy | None = None
            self.setup_time_s = time.perf_counter() - t0
            return

        # Cubic bounding box with margin so all points lie strictly inside.
        xmin, xmax = float(x_in.min()), float(x_in.max())
        ymin, ymax = float(y_in.min()), float(y_in.max())
        zmin, zmax = float(z_in.min()), float(z_in.max())
        span = max(xmax - xmin, ymax - ymin, zmax - zmin)
        if span <= 0.0:
            span = 1.0
        pad = 1.0e-6 * span
        extent = span + 2.0 * pad
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        cz = 0.5 * (zmin + zmax)
        ox, oy, oz = cx - 0.5 * extent, cy - 0.5 * extent, cz - 0.5 * extent
        self.root_origin = np.array([ox, oy, oz], dtype=np.float64)
        self.root_extent = float(extent)

        lev = (
            _select_point_fmm_level(
                n,
                kernel=knl,
                tol=self.config.tol,
                order=eff_order,
                max_leaf_size=eff_mls,
            )
            if eff_level is None
            else int(eff_level)
        )
        if lev < 0 or lev > 7:
            raise ValueError(f"level must be in [0, 7], got {lev!r}")
        self.level: int = lev
        self.nb: int = 1 << lev
        nb = self.nb
        n_cells = nb * nb * nb

        # Loopty O(N) binning & stable SoA box-ordered arrays
        (
            _cell_of_pt,
            cell_starts,
            self._perm,
            self._inv_perm,
            self._x_soa,
            self._y_soa,
            self._z_soa,
        ) = _run_octree_bin_and_reorder_loopty(
            x_in,
            y_in,
            z_in,
            ox,
            oy,
            oz,
            float(nb) / extent,
            nb,
        )

        # Compact non-empty leaf boxes
        cell_counts = np.diff(cell_starts)
        nonempty_cells = np.flatnonzero(cell_counts > 0).astype(np.int32)
        n_leaves = int(nonempty_cells.size)
        self.n_leaves: int = n_leaves

        self._cell_to_leaf = np.full(n_cells, -1, dtype=np.int32)
        self._cell_to_leaf[nonempty_cells] = np.arange(n_leaves, dtype=np.int32)

        self._leaf_starts = np.empty(n_leaves + 1, dtype=np.int32)
        self._leaf_starts[:n_leaves] = cell_starts[nonempty_cells]
        self._leaf_starts[n_leaves] = n
        self._leaf_starts_i64 = np.ascontiguousarray(
            self._leaf_starts[:-1], dtype=np.int64
        )
        self._leaf_ends_i64 = np.ascontiguousarray(
            self._leaf_starts[1:], dtype=np.int64
        )

        iz = nonempty_cells % nb
        rem = nonempty_cells // nb
        iy = rem % nb
        ix = rem // nb
        self._leaf_ix = np.ascontiguousarray(ix, dtype=np.int32)
        self._leaf_iy = np.ascontiguousarray(iy, dtype=np.int32)
        self._leaf_iz = np.ascontiguousarray(iz, dtype=np.int32)
        self._leaf_coords = np.ascontiguousarray(
            np.column_stack((ix, iy, iz)), dtype=np.int64
        )
        self._box_extent = extent / float(nb)
        self._leaf_cx = np.ascontiguousarray(
            ox + (ix.astype(np.float64) + 0.5) * self._box_extent, dtype=np.float64
        )
        self._leaf_cy = np.ascontiguousarray(
            oy + (iy.astype(np.float64) + 0.5) * self._box_extent, dtype=np.float64
        )
        self._leaf_cz = np.ascontiguousarray(
            oz + (iz.astype(np.float64) + 0.5) * self._box_extent, dtype=np.float64
        )
        self._leaf_starts_ro = np.ascontiguousarray(
            self._leaf_starts, dtype=np.int32
        )
        self._leaf_starts_ro.setflags(write=False)

        (
            self._tile_coords,
            self._tile_slot_idx,
            self._tile_self_starts,
            self._tile_self_nbrs,
            self._tile_pair_batches,
            self._tile_full_starts,
            self._tile_full_nbrs,
        ) = _build_leaf_p2p_tiles(
            n,
            n_leaves,
            nb,
            self._leaf_starts,
            self._cell_to_leaf,
            self._leaf_ix,
            self._leaf_iy,
            self._leaf_iz,
            self._x_soa,
            self._y_soa,
            self._z_soa,
        )
        from volumential.fmm._fast_native_kernels import (
            compute_miller_start,
            miller_cf_coefficients,
            schmidt_2d_tables,
            select_yukawa_squaring_steps,
        )

        max_list1_kr = kap * 2.0 * math.sqrt(3.0) * self._box_extent
        self._p2p_n_sq: int = (
            select_yukawa_squaring_steps(max_list1_kr) if knl == "yukawa" else 0
        )

        if lev >= 2:
            max_kappa_b = kap * extent * (0.5 ** min(2, lev))
            resolved_order = (
                _select_point_fmm_order(self.config.tol, kappa_b=max_kappa_b)
                if eff_order is None
                else int(eff_order)
            )
            self._hierarchy = _PureHostExpM2LHierarchy(
                self._leaf_coords,
                level=lev,
                root_extent=extent,
                kernel=knl,
                kappa=kap,
                tol=self.config.tol,
                order=resolved_order,
                precision=self.config.precision,
                precision_policy=self.config.precision_policy,
                use_merge_shift=self.config.use_merge_shift,
                m2m_mode=self.config.m2m_mode,
            )
            self.order: int = self._hierarchy.order
            (
                self._a_mat,
                self._b_mat,
                self._sec_shift,
                self._sh_cos_idx,
                self._sh_sin_idx,
            ) = schmidt_2d_tables(self.order)
            max_z = kap * 0.5 * math.sqrt(3.0) * self._box_extent
            n_mil = compute_miller_start(self.order, max_z)
            self._miller_c = miller_cf_coefficients(n_mil)
        else:
            self._hierarchy = None
            self.order = 0
            self._a_mat = np.empty((0, 0), dtype=np.float64)
            self._b_mat = np.empty((0, 0), dtype=np.float64)
            self._sec_shift = np.empty(0, dtype=np.float64)
            self._sh_cos_idx = np.empty((0, 0), dtype=np.int32)
            self._sh_sin_idx = np.empty((0, 0), dtype=np.int32)
            self._miller_c = np.empty(0, dtype=np.float64)

        self.setup_time_s: float = time.perf_counter() - t0

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        include_near: bool = True,
        include_far: bool = True,
        timing_data: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Evaluate the 3D point potential for *charges* in input point order."""
        q_in = np.ascontiguousarray(charges, dtype=np.float64)
        if q_in.ndim != 1 or q_in.size != self.n_points:
            raise ValueError(
                f"charges must have shape ({self.n_points},), got {q_in.shape!r}"
            )
        if self.n_points == 0:
            return np.empty(0, dtype=np.float64)

        with self._eval_lock:
            t_total0 = time.perf_counter()
            t_reorder0 = time.perf_counter()
            q_soa = np.ascontiguousarray(q_in[self._perm], dtype=np.float64)
            t_reorder = time.perf_counter() - t_reorder0

            u_near = np.zeros(self.n_points, dtype=np.float64)
            t_near = 0.0
            if include_near:
                t0 = time.perf_counter()
                u_near = _run_p2p_list1_loopty(
                    self._tile_coords,
                    self._tile_slot_idx,
                    self._tile_self_starts,
                    self._tile_self_nbrs,
                    self._tile_pair_batches,
                    self._tile_full_starts,
                    self._tile_full_nbrs,
                    q_soa,
                    kernel=self.kernel,
                    kappa=self.kappa,
                    n_sq=self._p2p_n_sq,
                    scale=self._near_scale,
                    ws_owner=self,
                )
                t_near = time.perf_counter() - t0

            t_p2m = t_m2m = t_m2l = t_l2l = t_l2p = 0.0
            u_far: np.ndarray | None = None
            if include_far and self._hierarchy is not None:
                n_sh = (self.order + 1) ** 2
                inv_b = 1.0 / self._box_extent
                w_dt = self._hierarchy.work_dtype

                # Scale-normalize charges when using narrowed-exponent far-field
                # (FP32/FP16) or extreme FP64 magnitudes to prevent overflow.
                q_max = float(np.max(np.abs(q_soa)))
                if not math.isfinite(q_max):
                    raise ValueError("charges contain non-finite values")
                if q_max == 0.0:
                    u_far = np.zeros(self.n_points, dtype=np.float64)
                else:
                    need_q_scale = (
                        w_dt != np.dtype(np.float64)
                        or q_max > 1.0e100
                        or q_max < 1.0e-100
                    )
                    q_scale = q_max if need_q_scale else 1.0
                    q_for_p2m = (
                        np.ascontiguousarray(q_soa / q_scale, dtype=np.float64)
                        if need_q_scale
                        else q_soa
                    )

                    t0 = time.perf_counter()
                    leaf_mpoles_f64 = np.empty(
                        (self.n_leaves, n_sh), dtype=np.float64
                    )
                    _run_p2m_schmidt_loopty(
                        is_yukawa=(self.kernel == "yukawa"),
                        inv_b=inv_b,
                        kappa=self.kappa,
                        leaf_starts=self._leaf_starts_ro,
                        cx=self._leaf_cx,
                        cy=self._leaf_cy,
                        cz=self._leaf_cz,
                        x_soa=self._x_soa,
                        y_soa=self._y_soa,
                        z_soa=self._z_soa,
                        q_soa=q_for_p2m,
                        a_mat=self._a_mat,
                        b_mat=self._b_mat,
                        sec_shift=self._sec_shift,
                        miller_c=self._miller_c,
                        sh_cos_idx=self._sh_cos_idx,
                        sh_sin_idx=self._sh_sin_idx,
                        mp_out=leaf_mpoles_f64,
                    )
                    t_p2m = time.perf_counter() - t0

                    mp_scale = 1.0
                    if w_dt != np.dtype(np.float64):
                        mp_max = float(np.max(np.abs(leaf_mpoles_f64)))
                        if not math.isfinite(mp_max):
                            raise OverflowError(
                                "multipole coefficients overflowed FP64"
                            )
                        if mp_max > 0.0:
                            mp_scale = mp_max
                            leaf_mpoles_f64 /= mp_scale

                    leaf_locals, t_m2m, t_m2l, t_l2l = (
                        self._hierarchy.run_m2m_m2l_l2l(leaf_mpoles_f64)
                    )
                    leaf_locals_f64 = np.ascontiguousarray(
                        leaf_locals, dtype=np.float64
                    )

                    t0 = time.perf_counter()
                    u_far = np.empty(self.n_points, dtype=np.float64)
                    _run_l2p_schmidt_loopty(
                        is_yukawa=(self.kernel == "yukawa"),
                        inv_b=inv_b,
                        kappa=self.kappa,
                        leaf_starts=self._leaf_starts_ro,
                        cx=self._leaf_cx,
                        cy=self._leaf_cy,
                        cz=self._leaf_cz,
                        x_soa=self._x_soa,
                        y_soa=self._y_soa,
                        z_soa=self._z_soa,
                        loc_in=leaf_locals_f64,
                        a_mat=self._a_mat,
                        b_mat=self._b_mat,
                        sec_shift=self._sec_shift,
                        miller_c=self._miller_c,
                        sh_cos_idx=self._sh_cos_idx,
                        sh_sin_idx=self._sh_sin_idx,
                        u_out=u_far,
                    )
                    t_l2p = time.perf_counter() - t0
                    if mp_scale != 1.0:
                        u_far *= mp_scale
                    if q_scale != 1.0:
                        u_far *= q_scale
                    if self._far_scale != 1.0:
                        u_far *= self._far_scale

            t_reorder1 = time.perf_counter()
            u_soa = u_near + u_far if u_far is not None else u_near
            u_out = np.ascontiguousarray(u_soa[self._inv_perm], dtype=np.float64)
            t_reorder += time.perf_counter() - t_reorder1

            t_far = t_p2m + t_m2m + t_m2l + t_l2l + t_l2p
            t_total = time.perf_counter() - t_total0
            timing = FastNativePointFMMTiming(
                tree_setup_s=self.setup_time_s,
                near_field_s=t_near,
                far_field_s=t_far,
                p2m_s=t_p2m,
                m2m_s=t_m2m,
                m2l_s=t_m2l,
                l2l_s=t_l2l,
                l2p_s=t_l2p,
                reorder_s=t_reorder,
                total_s=t_total,
            )
            self.last_timing = timing
            if timing_data is not None:
                timing_data.update(timing.to_dict())
            return u_out

    def evaluate_direct(
        self,
        charges: np.ndarray,
        target_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate exact C99/OpenMP direct summation for verification."""
        q_in = np.ascontiguousarray(charges, dtype=np.float64)
        if q_in.ndim != 1 or q_in.size != self.n_points:
            raise ValueError(
                f"charges must have shape ({self.n_points},), got {q_in.shape!r}"
            )
        if self.n_points == 0:
            return np.empty(0, dtype=np.float64)
        q_soa = np.ascontiguousarray(q_in[self._perm], dtype=np.float64)
        if target_indices is None:
            out_soa = _run_direct_eval_loopty(
                self._x_soa,
                self._y_soa,
                self._z_soa,
                q_soa,
                self._x_soa,
                self._y_soa,
                self._z_soa,
                is_yukawa=(self.kernel == "yukawa"),
                kappa=self.kappa,
                scale=self._near_scale,
            )
            return np.ascontiguousarray(out_soa[self._inv_perm], dtype=np.float64)

        t_in = np.ascontiguousarray(target_indices, dtype=np.int64)
        if t_in.size > 0 and (
            int(t_in.min()) < 0 or int(t_in.max()) >= self.n_points
        ):
            raise IndexError("target_indices out of range [0, N)")
        t_soa = np.ascontiguousarray(self._inv_perm[t_in], dtype=np.int64)
        return _run_direct_eval_loopty(
            self._x_soa,
            self._y_soa,
            self._z_soa,
            q_soa,
            np.ascontiguousarray(self._x_soa[t_soa], dtype=np.float64),
            np.ascontiguousarray(self._y_soa[t_soa], dtype=np.float64),
            np.ascontiguousarray(self._z_soa[t_soa], dtype=np.float64),
            is_yukawa=(self.kernel == "yukawa"),
            kappa=self.kappa,
            scale=self._near_scale,
        )


def make_fast_native_point_fmm(
    sources: np.ndarray,
    *,
    kernel: FastKernelKind = "laplace",
    kappa: float = 0.0,
    tol: float = 1.0e-9,
    order: int | None = None,
    normalization: KernelNormalization = "green",
    level: int | None = None,
    max_leaf_size: int | None = None,
    precision: str = "auto",
    use_merge_shift: bool = True,
    m2m_mode: str = "auto",
    points_layout: PointsLayout = "auto",
) -> FastNativePointFMM:
    """Factory creating a reusable :class:`FastNativePointFMM` instance."""
    return FastNativePointFMM(
        sources,
        kernel=kernel,
        kappa=kappa,
        tol=tol,
        order=order,
        normalization=normalization,
        level=level,
        max_leaf_size=max_leaf_size,
        precision=precision,
        use_merge_shift=use_merge_shift,
        m2m_mode=m2m_mode,
        points_layout=points_layout,
    )


def fast_native_point_fmm(
    sources: np.ndarray,
    charges: np.ndarray,
    *,
    kernel: FastKernelKind = "laplace",
    kappa: float = 0.0,
    tol: float = 1.0e-9,
    order: int | None = None,
    normalization: KernelNormalization = "green",
    level: int | None = None,
    max_leaf_size: int | None = None,
    precision: str = "auto",
    use_merge_shift: bool = True,
    m2m_mode: str = "auto",
    points_layout: PointsLayout = "auto",
    timing_data: dict[str, float] | None = None,
) -> np.ndarray:
    """One-shot 3D Laplace or Yukawa point sum via :class:`FastNativePointFMM`."""
    solver = FastNativePointFMM(
        sources,
        kernel=kernel,
        kappa=kappa,
        tol=tol,
        order=order,
        normalization=normalization,
        level=level,
        max_leaf_size=max_leaf_size,
        precision=precision,
        use_merge_shift=use_merge_shift,
        m2m_mode=m2m_mode,
        points_layout=points_layout,
    )
    return solver.evaluate(charges, timing_data=timing_data)


