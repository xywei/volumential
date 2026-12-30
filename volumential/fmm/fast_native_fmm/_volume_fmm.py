# SPDX-License-Identifier: MIT
"""Fast pure-host 3D uniform-grid volume FMM solver and near-field resolution."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.host import single_thread_blas
from volumential._runtime.native_c_backend import SolverCalls
from volumential.fmm.fast_native_fmm._host_hierarchy import _PureHostExpM2LHierarchy
from volumential.fmm.fast_native_fmm._loopty_ops import (
    _run_b3_gather_loopty,
    _run_b3_scatter_add_loopty,
    _run_octant_decode_loopty,
)
from volumential.fmm.fast_native_fmm._types import (
    _METHOD_OF_TABLE,
    FastKernelKind,
    FastNativeVolumeFMMConfig,
    FastNativeVolumeFMMTiming,
    _openmp_threads,
    _validate_kernel_args,
)
from volumential.fmm.list1_factored_table import FactoringMode, List1FactoredTable
from volumential.fmm.list1_fold import (
    List1Fold,
    folds_uniform_grid,
    validate_list1_fold,
)
from volumential.fmm.list1_sog_table import List1SOGTable
from volumential.fmm.near_field_manager import (
    NearFieldManager,
    NearFieldReport,
    clear_near_field_cache,
)
from volumential.fmm.near_field_selection import (
    NEAR_FIELD_REGISTRY,
    DensityKind,
    NearFieldChoice,
    NearFieldOption,
    NearFieldUnsupportedError,
    select_near_field_method,
    validate_density_kind,
    validate_near_field,
)


def clear_fast_native_volume_table_cache() -> None:
    """Clear the in-memory cache of near-field tables of uniform grids."""
    clear_near_field_cache()




def _resolve_uniform_near_field(
    *,
    near_field: NearFieldOption,
    factoring_mode: FactoringMode | None,
    list1_fold: List1Fold,
    density: DensityKind,
    quad_order: int,
    n_boxes: int,
    kernel: FastKernelKind,
    tol: float,
    max_memory_bytes: int | None,
) -> NearFieldChoice:
    """Combine the option ``near_field`` with the two older options.

    ``factoring_mode`` and ``list1_fold`` each fix one half of a table method.
    With ``near_field="auto"`` they are kept; with a named method they must agree.
    """
    requested = validate_near_field(near_field)
    if factoring_mode not in (None, "pde_conforming", "exact_orbit"):
        raise ValueError(
            "factoring_mode must be 'pde_conforming', 'exact_orbit' or None, "
            f"got {factoring_mode!r}"
        )

    def choose(method: NearFieldOption) -> NearFieldChoice:
        return select_near_field_method(
            kernel,
            quad_order=quad_order,
            tol=tol,
            density=density,
            n_boxes=n_boxes,
            n_threads=_openmp_threads(),
            max_memory_bytes=max_memory_bytes,
            solver="uniform",
            near_field=method,
        )

    if factoring_mode is None and list1_fold == "auto":
        return choose(requested)
    if requested == "auto":
        mode: FactoringMode = factoring_mode or (
            "pde_conforming" if density == "resolved" else "exact_orbit"
        )
        folded = folds_uniform_grid(
            list1_fold, quad_order=quad_order, n_boxes=n_boxes
        )
        try:
            choice = choose(_METHOD_OF_TABLE[mode, folded])
        except NearFieldUnsupportedError:
            if list1_fold != "auto" or not folded:
                raise
            # The fold was not asked for, and the memory limit rules it out.
            choice = choose(_METHOD_OF_TABLE[mode, False])
        asked = [
            f"{name}={value!r}"
            for name, value in (
                ("factoring_mode", factoring_mode),
                ("list1_fold", list1_fold),
            )
            if value not in (None, "auto")
        ]
        return replace(
            choice,
            requested="auto",
            rationale=f"{choice.method!r}: {' and '.join(asked)} was given.",
            alternatives=tuple(
                replace(alt, reason="the older options were given")
                if alt.supported
                else alt
                for alt in choice.alternatives
            ),
        )
    choice = choose(requested)
    agrees = {
        (mode, folded)
        for (mode, folded), method in _METHOD_OF_TABLE.items()
        if method == requested
        and factoring_mode in (None, mode)
        and (list1_fold == "auto" or list1_fold is folded)
    }
    if not agrees:
        raise ValueError(
            f"near_field={requested!r} contradicts factoring_mode="
            f"{factoring_mode!r} and list1_fold={list1_fold!r}; leave them out"
        )
    return choice




class FastNativeVolumeFMM:
    """End-to-end 3D volume potential FMM pairing a List-1 near field of choice
    (:mod:`volumential.fmm.near_field_selection`) with native-C 6-cone ExpM2L
    far-field.

    Solves

    .. math::

        u(\\mathbf{x}) = \\int_{[a, b]^3} G(\\mathbf{x} - \\mathbf{y})
        f(\\mathbf{y})\\,d\\mathbf{y}

    on a uniform :math:`(2^L)^3` octree with order-:math:`q` tensor-product
    Gauss--Legendre nodes (:math:`N = 8^L q^3` unknowns), with zero PyOpenCL
    and zero ``boxtree`` dependencies.
    """

    def __init__(
        self,
        config: FastNativeVolumeFMMConfig | None = None,
        *,
        level: int | None = None,
        quad_order: int | None = None,
        kernel: FastKernelKind | None = None,
        kappa: float | None = None,
        tol: float | None = None,
        order: int | None = None,
        domain: tuple[float, float] | None = None,
        factoring_mode: FactoringMode | None = None,
        precision: str | None = None,
        use_merge_shift: bool | None = None,
        m2m_mode: str | None = None,
        use_c_list1_driver: bool | None = None,
        use_table_cache: bool | None = None,
        list1_fold: List1Fold | None = None,
        near_field: NearFieldOption | None = None,
        density: DensityKind | None = None,
        near_field_max_bytes: int | None = None,
    ) -> None:
        """Initialize the 3D GL grid, the near-field table, and ExpM2L plans."""
        base = FastNativeVolumeFMMConfig() if config is None else config
        eff_level = base.level if level is None else int(level)
        eff_q = base.quad_order if quad_order is None else int(quad_order)
        eff_kernel = base.kernel if kernel is None else kernel
        eff_kappa = base.kappa if kappa is None else kappa
        eff_tol = base.tol if tol is None else float(tol)
        eff_order = base.order if order is None else order
        eff_dom = base.domain if domain is None else domain
        eff_fmode = base.factoring_mode if factoring_mode is None else factoring_mode
        eff_prec = base.precision if precision is None else precision
        eff_ms = base.use_merge_shift if use_merge_shift is None else use_merge_shift
        eff_m2m = base.m2m_mode if m2m_mode is None else m2m_mode
        eff_c_l1 = (
            base.use_c_list1_driver
            if use_c_list1_driver is None
            else bool(use_c_list1_driver)
        )
        eff_tcache = (
            base.use_table_cache
            if use_table_cache is None
            else bool(use_table_cache)
        )
        eff_fold = validate_list1_fold(
            base.list1_fold if list1_fold is None else list1_fold
        )
        eff_near = base.near_field if near_field is None else near_field
        eff_density = validate_density_kind(
            base.density if density is None else density
        )
        eff_max_bytes = (
            base.near_field_max_bytes
            if near_field_max_bytes is None
            else near_field_max_bytes
        )

        if eff_level < 1 or eff_level > 6:
            raise ValueError(f"level must be in [1, 6], got {eff_level!r}")
        if eff_q < 2:
            raise ValueError(f"quad_order must be >= 2, got {eff_q!r}")
        a_dom, b_dom = float(eff_dom[0]), float(eff_dom[1])
        if not (math.isfinite(a_dom) and math.isfinite(b_dom) and b_dom > a_dom):
            raise ValueError(f"domain must satisfy a < b, got {eff_dom!r}")

        knl, kap, _, _ = _validate_kernel_args(eff_kernel, eff_kappa, "green")
        #: The near-field method in use and why.
        self.near_field_choice: NearFieldChoice = _resolve_uniform_near_field(
            near_field=eff_near,
            factoring_mode=eff_fmode,
            list1_fold=eff_fold,
            density=eff_density,
            quad_order=eff_q,
            n_boxes=8**eff_level,
            kernel=knl,
            tol=eff_tol,
            max_memory_bytes=eff_max_bytes,
        )
        #: Whether mirrored neighbours share products (:mod:`.list1_fold`).
        self.uses_folded_list1: bool = NEAR_FIELD_REGISTRY[
            self.near_field_choice.method
        ].folded
        #: The kind of table in use, ``None`` with the sum of Gaussians.
        self.factoring_mode: FactoringMode | None = next(
            (
                mode
                for (mode, _), method in _METHOD_OF_TABLE.items()
                if method == self.near_field_choice.method
            ),
            None,
        )
        # The options stay as they were given, so that a solver built from this
        # configuration with other options chooses anew.
        self.config = FastNativeVolumeFMMConfig(
            level=eff_level,
            quad_order=eff_q,
            kernel=knl,
            kappa=kap,
            tol=eff_tol,
            order=eff_order,
            domain=(a_dom, b_dom),
            factoring_mode=eff_fmode,
            precision=eff_prec,
            precision_policy=base.precision_policy,
            use_merge_shift=bool(eff_ms),
            m2m_mode=eff_m2m,
            use_c_list1_driver=eff_c_l1,
            use_table_cache=eff_tcache,
            list1_fold=eff_fold,
            near_field=eff_near,
            density=eff_density,
            near_field_max_bytes=eff_max_bytes,
        )

        t0 = time.perf_counter()
        self.level: int = eff_level
        self.nb: int = 1 << eff_level
        self.quad_order: int = eff_q
        self.n_q: int = eff_q**3
        self.n_boxes: int = self.nb**3
        self.n_dof: int = self.n_boxes * self.n_q
        self.kernel: FastKernelKind = knl
        self.kappa: float = kap
        self.domain: tuple[float, float] = (a_dom, b_dom)
        self.root_extent: float = b_dom - a_dom
        self.box_extent: float = self.root_extent / float(self.nb)
        self._box_vol: float = self.box_extent**3
        # Arrays and bound calls that stay from one solve to the next.
        self._solver_calls = SolverCalls()

        # Canonical 3D Gauss-Legendre nodes on [-0.5, 0.5]^3 and box weights
        xi_1d, w_1d = leggauss(eff_q)
        xi_u = 0.5 * xi_1d
        w_u = 0.5 * w_1d
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        self._unit_pts = np.ascontiguousarray(
            np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())), dtype=np.float64
        )
        self._unit_weights = np.ascontiguousarray(
            np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel(),
            dtype=np.float64,
        )
        self._box_weights = np.ascontiguousarray(
            self._unit_weights * self._box_vol,
            dtype=np.float64,
        )

        # Uniform leaf box coordinates in lexicographic (ix, iy, iz) order
        ar = np.arange(self.nb, dtype=np.int64)
        bx, by, bz = np.meshgrid(ar, ar, ar, indexing="ij")
        self._leaf_coords = np.ascontiguousarray(
            np.column_stack((bx.ravel(), by.ravel(), bz.ravel())), dtype=np.int64
        )

        # Only the table of the chosen method is built.
        self.near_field_manager = NearFieldManager(
            eff_q,
            kernel=knl,
            kappa=kap,
            box_extent=self.box_extent,
            tol=eff_tol,
            use_cache=eff_tcache,
        )
        near_table = self.near_field_manager.get(self.near_field_choice.method)
        self._list1_scale: float = near_table.scale
        #: The factored table, ``None`` with ``near_field="sog"``.
        self.list1_table: List1FactoredTable | None = None
        #: The sum-of-Gaussians table, ``None`` with every other method.
        self.sog_table: List1SOGTable | None = None
        if isinstance(near_table.table, List1SOGTable):
            self.sog_table = near_table.table
        else:
            self.list1_table = near_table.table
            self._pack_factored_list1(near_table.table)

        # Pure-host native-C ExpM2L far-field hierarchy
        if eff_level >= 2:
            self._hierarchy: _PureHostExpM2LHierarchy | None = (
                _PureHostExpM2LHierarchy(
                    self._leaf_coords,
                    level=eff_level,
                    root_extent=self.root_extent,
                    kernel=knl,
                    kappa=kap,
                    tol=eff_tol,
                    order=eff_order,
                    precision=eff_prec,
                    precision_policy=base.precision_policy,
                    use_merge_shift=bool(eff_ms),
                    m2m_mode=eff_m2m,
                    calls=self._solver_calls,
                )
            )
            self.order: int = self._hierarchy.order
            w_dt = self._hierarchy.work_dtype
            from volumential.fmm.exp_m2l import eval_regular_solid_harmonics

            r_mat = eval_regular_solid_harmonics(
                self.order,
                self._unit_pts[:, 0],
                self._unit_pts[:, 1],
                self._unit_pts[:, 2],
                kappa_b=self.kappa * self.box_extent,
            )  # (n_q, n_sh)
            # Fold unit GL weights into P2M (box volume applied in FP64 after L2P
            # so narrowed-exponent FP32/FP16 far-field stays O(1)).
            self._p2m_w_mat = np.ascontiguousarray(
                self._unit_weights[:, None] * r_mat, dtype=w_dt
            )
            self._l2p_mat_t = np.ascontiguousarray(r_mat.T, dtype=w_dt)
        else:
            self._hierarchy = None
            self.order = 0
            self._p2m_w_mat = np.empty((0, 0), dtype=np.float64)
            self._l2p_mat_t = np.empty((0, 0), dtype=np.float64)

        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: FastNativeVolumeFMMTiming | None = None

    def _pack_factored_list1(self, table: List1FactoredTable) -> None:
        """Prepare the index tables and buffers of the unfolded C driver."""
        self._src_perm_i32: tuple[np.ndarray, ...] = tuple(
            np.ascontiguousarray(p, dtype=np.int32) for p in table.src_perm_gather
        )
        self._src_refl_f64: tuple[np.ndarray, ...] = tuple(
            np.ascontiguousarray(s, dtype=np.float64) for s in table._src_refl_signs
        )
        self._tgt_refl_f64: tuple[np.ndarray, ...] = tuple(
            np.ascontiguousarray(s, dtype=np.float64) for s in table._tgt_refl_signs
        )
        self._node_perm_i32: dict[tuple[int, int, int], np.ndarray] = {
            d: np.ascontiguousarray(p, dtype=np.int32)
            for d, p in table._offset_node_perm.items()
        }
        self._oct_node_idx_i32 = np.ascontiguousarray(
            table._oct_node_idx, dtype=np.int32
        )
        self._oct_par_signs_f64 = np.ascontiguousarray(
            table._oct_par_signs, dtype=np.float64
        )
        for arr_p in self._src_perm_i32:
            arr_p.setflags(write=False)
        for arr_p in self._node_perm_i32.values():
            arr_p.setflags(write=False)
        self._oct_node_idx_i32.setflags(write=False)
        # Reused per-offset L3-friendly scratch buffers
        n_rows = 0 if self.uses_folded_list1 else self.n_boxes
        self._l1_x_buf = np.empty((n_rows, table.n_src_active), dtype=np.float64)
        self._l1_y_tmp = np.empty((n_rows, table.n_tgt_modes), dtype=np.float64)

    def near_field_report(self) -> NearFieldReport:
        """Return the near-field method in use, why, its memory and build time.

        The folded copies are made in the first solve, so their memory shows
        after it. The work arrays of the sum of Gaussians live only during an
        apply; their size is included.
        """
        if self.sog_table is not None:
            return self.near_field_manager.report(
                self.near_field_choice, work_bytes=2 * self.n_dof * 8
            )
        return self.near_field_manager.report(
            self.near_field_choice,
            work_arrays=(
                self._src_perm_i32,
                self._src_refl_f64,
                self._tgt_refl_f64,
                self._node_perm_i32,
                self._oct_node_idx_i32,
                self._oct_par_signs_f64,
                self._l1_x_buf,
                self._l1_y_tmp,
            ),
        )

    def grid_points(self) -> np.ndarray:
        """Return volume quadrature coordinates of shape ``(nb, nb, nb, q^3, 3)``."""
        a_dom = self.domain[0]
        h = self.box_extent
        ctrs = a_dom + (self._leaf_coords.astype(np.float64) + 0.5) * h
        pts = ctrs[:, None, :] + h * self._unit_pts[None, :, :]
        return np.ascontiguousarray(
            pts.reshape(self.nb, self.nb, self.nb, self.n_q, 3), dtype=np.float64
        )

    def flat_points_and_weights(self) -> tuple[np.ndarray, np.ndarray]:
        """Return flat ``(pts_3xN, weights_N)`` in ``(nb, nb, nb, q^3)`` order."""
        pts_3 = np.ascontiguousarray(
            self.grid_points().reshape(self.n_dof, 3).T, dtype=np.float64
        )
        w = np.ascontiguousarray(
            np.tile(self._box_weights, self.n_boxes), dtype=np.float64
        )
        return pts_3, w

    def _apply_factored_list1_c(self, f_grid: np.ndarray) -> np.ndarray:
        """Apply ``self.list1_table`` with L3-resident C99/OpenMP + BLAS DGEMM."""
        fl1 = self.list1_table
        assert fl1 is not None
        nb = self.nb
        m_src = fl1.n_src_active
        m_tgt = fl1.n_tgt_modes

        # 1. O(q^4) separable Chebyshev encode + muted-mode stripping
        src_act, cheb_raw = fl1.encode_source_boxes(f_grid)
        src_act_c = np.ascontiguousarray(src_act, dtype=np.float64)
        src_act_2d = src_act_c.reshape(self.n_boxes, m_src)
        u_fold = (
            fl1.apply_folded_grid_modes(src_act_c, cheb_raw)
            if self.uses_folded_list1
            else None
        )

        if fl1.config.factoring_mode == "pde_conforming":
            assert fl1._self_residual_core is not None
            assert fl1._u_oct_by_par is not None
            u_modes = np.ascontiguousarray(
                fl1._self_residual_core.apply(src_act_c)
                if u_fold is None
                else u_fold,
                dtype=np.float64,
            )
            u_modes_2d = u_modes.reshape(self.n_boxes, m_tgt)

            # 2. Per-offset L3-resident Loopty gather -> BLAS DGEMM -> scatter-add
            for oid in range(3) if u_fold is None else ():
                orb = fl1.orbit_factors[oid]
                for delta in fl1._offsets_by_orbit[oid]:
                    dx, dy, dz = delta
                    _, _, _, perm_idx, refl_mask = fl1._offset_meta[delta]
                    tx0, tx1 = max(0, dx), nb + min(0, dx)
                    ty0, ty1 = max(0, dy), nb + min(0, dy)
                    tz0, tz1 = max(0, dz), nb + min(0, dz)
                    sx0, sx1 = max(0, -dx), nb + min(0, -dx)
                    sy0, sy1 = max(0, -dy), nb + min(0, -dy)
                    sz0, sz1 = max(0, -dz), nb + min(0, -dz)
                    n_pairs = (sx1 - sx0) * (sy1 - sy0) * (sz1 - sz0)
                    if n_pairs <= 0:
                        continue
                    x_view = self._l1_x_buf[:n_pairs]
                    refl_arr = (
                        self._src_refl_f64[refl_mask] if refl_mask != 0 else None
                    )
                    _run_b3_gather_loopty(
                        nb,
                        sx0,
                        sx1,
                        sy0,
                        sy1,
                        sz0,
                        sz1,
                        src_act_2d,
                        self._src_perm_i32[perm_idx],
                        refl_arr,
                        x_view,
                    )
                    y_canon = np.ascontiguousarray(
                        orb.apply(x_view), dtype=np.float64
                    )
                    blocks_pi = fl1._a_perm_blocks[perm_idx]
                    if blocks_pi is None:
                        tgt_refl_arr = (
                            self._tgt_refl_f64[refl_mask]
                            if refl_mask != 0
                            else None
                        )
                        _run_b3_scatter_add_loopty(
                            nb,
                            tx0,
                            tx1,
                            ty0,
                            ty1,
                            tz0,
                            tz1,
                            y_canon,
                            None,
                            tgt_refl_arr,
                            u_modes_2d,
                        )
                    else:
                        if refl_mask != 0:
                            y_canon *= self._tgt_refl_f64[refl_mask][None, :]
                        y_perm = self._l1_y_tmp[:n_pairs]
                        for rows_out, cols_in, blk_t in blocks_pi:
                            y_perm[:, rows_out] = y_canon[:, cols_in] @ blk_t
                        _run_b3_scatter_add_loopty(
                            nb,
                            tx0,
                            tx1,
                            ty0,
                            ty1,
                            tz0,
                            tz1,
                            y_perm,
                            None,
                            None,
                            u_modes_2d,
                        )

            # 3. Fused 8-parity octant butterfly decode via Loopty BLIS GEMM
            from volumential.fmm._list1_factored_kernels import loopty_matmul

            n_oct = int(fl1._u_oct_by_par[0].shape[0])
            u_flat = u_modes.reshape(self.n_boxes, m_tgt)
            c_flat = cheb_raw.reshape(self.n_boxes, self.n_q)
            oct_all = np.zeros((8, self.n_boxes, n_oct), dtype=np.float64)
            u_oct_by_par = fl1._u_oct_by_par
            s_oct_by_par = fl1._s_raw_oct_by_par
            s_tmp: np.ndarray | None = (
                np.empty((self.n_boxes, n_oct), dtype=np.float64)
                if s_oct_by_par is not None
                else None
            )
            for p in range(8):
                cols_p = fl1._tgt_par_indices[p]
                if cols_p.size:
                    loopty_matmul(
                        u_flat[:, cols_p], u_oct_by_par[p].T, out=oct_all[p]
                    )
                if s_oct_by_par is not None and s_tmp is not None:
                    c_cols_p = fl1._cheb_par_indices[p]
                    if c_cols_p.size:
                        loopty_matmul(
                            c_flat[:, c_cols_p], s_oct_by_par[p].T, out=s_tmp
                        )
                        oct_all[p] += s_tmp
            out = np.empty((self.n_boxes, self.n_q), dtype=np.float64)
            _run_octant_decode_loopty(
                oct_all,
                self._oct_node_idx_i32,
                self._oct_par_signs_f64,
                out,
            )
            return out.reshape(nb, nb, nb, self.n_q)

        # exact_orbit mode
        if u_fold is not None:
            return np.ascontiguousarray(u_fold, dtype=np.float64)
        assert fl1._self_weyl is not None
        out = np.ascontiguousarray(
            fl1._self_weyl.apply(f_grid.reshape(self.n_boxes, self.n_q)).reshape(
                nb, nb, nb, self.n_q
            ),
            dtype=np.float64,
        )
        out_2d = out.reshape(self.n_boxes, self.n_q)
        for oid in range(3):
            orb = fl1.orbit_factors[oid]
            for delta in fl1._offsets_by_orbit[oid]:
                dx, dy, dz = delta
                _, _, _, perm_idx, refl_mask = fl1._offset_meta[delta]
                tx0, tx1 = max(0, dx), nb + min(0, dx)
                ty0, ty1 = max(0, dy), nb + min(0, dy)
                tz0, tz1 = max(0, dz), nb + min(0, dz)
                sx0, sx1 = max(0, -dx), nb + min(0, -dx)
                sy0, sy1 = max(0, -dy), nb + min(0, -dy)
                sz0, sz1 = max(0, -dz), nb + min(0, -dz)
                n_pairs = (sx1 - sx0) * (sy1 - sy0) * (sz1 - sz0)
                if n_pairs <= 0:
                    continue
                x_view = self._l1_x_buf[:n_pairs]
                refl_arr = (
                    self._src_refl_f64[refl_mask] if refl_mask != 0 else None
                )
                _run_b3_gather_loopty(
                    nb,
                    sx0,
                    sx1,
                    sy0,
                    sy1,
                    sz0,
                    sz1,
                    src_act_2d,
                    self._src_perm_i32[perm_idx],
                    refl_arr,
                    x_view,
                )
                y_canon = np.ascontiguousarray(orb.apply(x_view), dtype=np.float64)
                _run_b3_scatter_add_loopty(
                    nb,
                    tx0,
                    tx1,
                    ty0,
                    ty1,
                    tz0,
                    tz1,
                    y_canon,
                    self._node_perm_i32[delta],
                    None,
                    out_2d,
                )
        return out

    def solve(
        self,
        f_grid: np.ndarray,
        *,
        include_near: bool = True,
        include_far: bool = True,
        timing_data: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Evaluate the 3D volume potential on uniform grid density *f_grid*.

        Parameters
        ----------
        f_grid:
            Nodal density array of shape ``(nb, nb, nb, q^3)`` or flat ``(N,)``.
        include_near:
            Whether to include the near field (List 1).
        include_far:
            Whether to include the native-C ExpM2L far-field.
        timing_data:
            Optional mutable dictionary populated with stage timings in seconds.

        Returns
        -------
        numpy.ndarray
            Volume potential matching the shape of *f_grid*.
        """
        arr = np.asarray(f_grid, dtype=np.float64)
        orig_shape = arr.shape
        if arr.ndim == 1 and arr.size == self.n_dof:
            f_4d = np.ascontiguousarray(
                arr.reshape(self.nb, self.nb, self.nb, self.n_q), dtype=np.float64
            )
        elif arr.shape == (self.nb, self.nb, self.nb, self.n_q):
            f_4d = np.ascontiguousarray(arr, dtype=np.float64)
        else:
            raise ValueError(
                f"Expected f_grid shape {(self.nb, self.nb, self.nb, self.n_q)} "
                f"or ({self.n_dof},), got {arr.shape!r}"
            )

        with self._solver_calls.solving(), single_thread_blas():
            t_total0 = time.perf_counter()
            t_near = 0.0
            u_near: np.ndarray | None = None
            if include_near:
                t0 = time.perf_counter()
                if self.sog_table is not None:
                    u_near = np.asarray(
                        self.sog_table.apply_grid(f_4d), dtype=np.float64
                    )
                elif self.config.use_c_list1_driver:
                    u_near = self._apply_factored_list1_c(f_4d)
                else:
                    assert self.list1_table is not None
                    u_near = np.asarray(
                        self.list1_table.apply_grid(
                            f_4d, list1_fold=self.uses_folded_list1
                        ),
                        dtype=np.float64,
                    )
                if self._list1_scale != 1.0:
                    u_near *= self._list1_scale
                t_near = time.perf_counter() - t0

            t_p2m = t_m2m = t_m2l = t_l2l = t_l2p = 0.0
            u_far: np.ndarray | None = None
            if include_far and self._hierarchy is not None:
                w_dt = self._hierarchy.work_dtype
                f_boxes = f_4d.reshape(self.n_boxes, self.n_q)
                f_max = float(np.max(np.abs(f_boxes)))
                if not math.isfinite(f_max):
                    raise ValueError("f_grid contains non-finite values")
                if f_max == 0.0:
                    u_far = np.zeros(
                        (self.nb, self.nb, self.nb, self.n_q), dtype=np.float64
                    )
                else:
                    need_f_scale = (
                        w_dt != np.dtype(np.float64)
                        or f_max > 1.0e100
                        or f_max < 1.0e-100
                    )
                    f_scale = f_max if need_f_scale else 1.0
                    if need_f_scale:
                        f_boxes_w = np.ascontiguousarray(
                            f_boxes / f_scale, dtype=w_dt
                        )
                    elif w_dt != np.dtype(np.float64):
                        f_boxes_w = np.ascontiguousarray(f_boxes, dtype=w_dt)
                    else:
                        f_boxes_w = f_boxes

                    # Loopty BLIS-packed GEMM P2M
                    from volumential.fmm._list1_factored_kernels import (
                        loopty_matmul,
                    )

                    t0 = time.perf_counter()
                    leaf_mpoles = self._solver_calls.empty(
                        f"mpole {self.level}",
                        (self.n_boxes, self._p2m_w_mat.shape[1]),
                        w_dt,
                    )
                    loopty_matmul(f_boxes_w, self._p2m_w_mat, out=leaf_mpoles)
                    t_p2m = time.perf_counter() - t0

                    leaf_locals, t_m2m, t_m2l, t_l2l = (
                        self._hierarchy.run_m2m_m2l_l2l(leaf_mpoles)
                    )

                    # Loopty BLIS-packed GEMM L2P + FP64 rescaling
                    t0 = time.perf_counter()
                    u_far_2d = loopty_matmul(leaf_locals, self._l2p_mat_t)
                    t_l2p = time.perf_counter() - t0
                    u_far_f64 = np.asarray(u_far_2d, dtype=np.float64)
                    if self._box_vol != 1.0:
                        u_far_f64 *= self._box_vol
                    if f_scale != 1.0:
                        u_far_f64 *= f_scale
                    u_far = u_far_f64.reshape(
                        self.nb, self.nb, self.nb, self.n_q
                    )

            if u_near is not None and u_far is not None:
                u_out = u_near + u_far
            elif u_near is not None:
                u_out = u_near
            elif u_far is not None:
                u_out = u_far
            else:
                u_out = np.zeros(
                    (self.nb, self.nb, self.nb, self.n_q), dtype=np.float64
                )

            t_far = t_p2m + t_m2m + t_m2l + t_l2l + t_l2p
            t_total = time.perf_counter() - t_total0
            timing = FastNativeVolumeFMMTiming(
                setup_s=self.setup_time_s,
                near_field_s=t_near,
                far_field_s=t_far,
                p2m_s=t_p2m,
                m2m_s=t_m2m,
                m2l_s=t_m2l,
                l2l_s=t_l2l,
                l2p_s=t_l2p,
                total_s=t_total,
            )
            self.last_timing = timing
            if timing_data is not None:
                timing_data.update(timing.to_dict())
            return self._solver_calls.release(u_out).reshape(orig_shape)


def make_fast_native_volume_fmm(
    *,
    level: int = 3,
    quad_order: int = 4,
    kernel: FastKernelKind = "laplace",
    kappa: float = 0.0,
    tol: float = 1.0e-9,
    order: int | None = None,
    domain: tuple[float, float] = (-1.0, 1.0),
    factoring_mode: FactoringMode | None = None,
    precision: str = "auto",
    use_merge_shift: bool = True,
    m2m_mode: str = "auto",
    use_c_list1_driver: bool = True,
    use_table_cache: bool = True,
    list1_fold: List1Fold = "auto",
    near_field: NearFieldOption = "auto",
    density: DensityKind = "resolved",
    near_field_max_bytes: int | None = None,
) -> FastNativeVolumeFMM:
    """Factory creating a reusable :class:`FastNativeVolumeFMM` solver.

    The arguments are those of :class:`FastNativeVolumeFMMConfig`.
    """
    return FastNativeVolumeFMM(
        level=level,
        quad_order=quad_order,
        kernel=kernel,
        kappa=kappa,
        tol=tol,
        order=order,
        domain=domain,
        factoring_mode=factoring_mode,
        precision=precision,
        use_merge_shift=use_merge_shift,
        m2m_mode=m2m_mode,
        use_c_list1_driver=use_c_list1_driver,
        use_table_cache=use_table_cache,
        list1_fold=list1_fold,
        near_field=near_field,
        density=density,
        near_field_max_bytes=near_field_max_bytes,
    )

