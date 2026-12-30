# SPDX-License-Identifier: MIT
"""Base PDE-conforming leaf-stage engine class."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import _WeakCacheDict
from volumential._runtime.native_c_backend import SolverCalls
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY,
    PrecisionPolicy,
    PrecisionReport,
    PrecisionTrace,
)
from volumential.fmm.list1_fold import List1FoldUnsupportedError
from volumential.fmm.near_field_selection import refuse_near_field_method
from volumential.fmm.pde_conforming.basis import (
    _OctantButterflyMeta,
    _ParitySparseMatrixDev,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    _ParsedPDEKernel,
)
from volumential.fmm.pde_conforming.engine._base_eval import (
    _decode_extra_tail_impl,
    _decode_u_H_to_pot_batch_impl,
    _decode_u_H_to_pot_impl,
    _encode_src_modes_batch_impl,
    _encode_src_modes_impl,
    _eval_direct_target_batch_impl,
    _eval_direct_target_impl,
    _get_batch_box_indices_impl,
    _get_batch_box_scales_impl,
    _normalize_batch_rhs_input_impl,
    _run_octant_butterfly_scatter_impl,
    _run_parity_matvec_impl,
)
from volumential.fmm.pde_conforming.engine._base_native_c import (
    _decode_u_H_to_pot_native_c_impl,
    _encode_src_modes_native_c_impl,
    _ensure_native_c_host_state_impl,
    _eval_direct_target_native_c_impl,
    _nc_calls_impl,
)
from volumential.fmm.pde_conforming.engine._helpers import (
    _PDEConformingFallbackError,
    _require_pyopencl,
    _TargetKernelState,
    logger,
)
from volumential.fmm.pde_conforming.kernels import _compact_index_array
from volumential.tables.list1 import List1CanonicalCSRPlan


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class BasePDEConformingEngine:
    """Shared PDE-conforming leaf-stage engine for Sumpy and FMMLib wranglers.

    Owns common compatibility validation, canonical GL-to-Chebyshev geometry
    and modal basis setup, oblique muted-bubble stripping, compressed List 1
    CSR assembly, online local particular-solution evaluation, and octant-folded
    decoding via :mod:`volumential.fmm.pde_conforming.kernels`.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        """Bind *wrangler* and *config* with a per-engine OpenCL memory pool."""
        self.wrangler = wrangler
        self.config = config
        if getattr(wrangler, "queue", None) is not None:
            _require_pyopencl()
            import pyopencl.tools as cl_tools

            self._mem_pool: Any = cl_tools.MemoryPool(
                cl_tools.ImmediateAllocator(wrangler.queue)
            )
        else:
            self._mem_pool = None
        self._setup_done = False
        #: Seconds that the set-up took, ``None`` before it.
        self.setup_s: float | None = None
        self.uses_folded_list1: bool = False
        self.fallback_reason: str | None = None
        self.precision_report: PrecisionReport | None = None
        self.precision_mode: str = "fp64"
        self._precision_policy: PrecisionPolicy = (
            DEFAULT_PRECISION_POLICY
            if config.precision_policy is None
            else config.precision_policy
        )
        self._last_safety_margin: float | None = None
        self._last_precision_fallback_reason: str | None = None
        self.fp64_table_dense_bytes: int = 0
        self._pending_h_accum: list[Any] | None = None
        self._cached_src_raw: Any = None
        self._cached_src_act: Any = None
        self._pending_h_accum_batch: list[Any] | None = None
        self._cached_src_raw_batch: Any = None
        self._cached_src_act_batch: Any = None
        self._batch_idx_cache: _WeakCacheDict = _WeakCacheDict()
        self._batch_scale_cache: _WeakCacheDict = _WeakCacheDict()
        self._nc_host_ready: bool = False
        self._nc_scratch: Any = None
        self._nc_own_calls = SolverCalls()
        self._nc_box_range_host: np.ndarray | None = None
        self._nc_box_range_slices: dict[int, np.ndarray] = {}

    @property
    def list1_fold_bytes(self) -> int:
        """Bytes that the folded List 1 keeps next to the tables.

        This is not part of ``table_bytes``. It is zero before the first
        apply, which builds the fold. With ``backend="opencl"`` it includes the
        copies on the device.
        """
        folds = [
            getattr(st.orbit_plan, "_list1_fold", None)
            for st in getattr(self, "_target_states", ())
        ]
        return sum(f.nbytes + f.device_bytes for f in folds if f is not None)

    @property
    def precision_trace(self) -> PrecisionTrace | None:
        """Return lightweight precision observability trace once setup completes."""
        if self.precision_report is None:
            return None
        fp64_bytes = (
            self.fp64_table_dense_bytes
            if self.fp64_table_dense_bytes > 0
            else getattr(self, "table_dense_bytes", None)
        )
        return PrecisionTrace(
            report=self.precision_report,
            table_bytes=getattr(self, "table_bytes", None),
            fp64_table_bytes=fp64_bytes,
            dynamic_range_safety_margin=self._last_safety_margin,
            fallback_reason=(
                self._last_precision_fallback_reason
                or self.precision_report.fallback_reason
            ),
        )

    def ensure_ready(self) -> bool:
        """Run the engine setup once; return ``False`` if it fell back.

        A ``_PDEConformingFallbackError`` raised by a computed accuracy check
        during setup is recorded in ``fallback_reason`` and logged, and the
        wrangler then evaluates the near field with the plain tables.
        """
        if self.fallback_reason is not None:
            return False
        if self._setup_done:
            return True
        start = time.perf_counter()
        try:
            self._ensure_setup()
        except List1FoldUnsupportedError as exc:
            if self.config.allow_fallback:
                raise
            raise refuse_near_field_method(
                "folded_pde", str(exc), ("pde", "plain")
            ) from exc
        except _PDEConformingFallbackError as exc:
            if not self.config.allow_fallback:
                raise refuse_near_field_method(
                    "folded_pde" if self.config.list1_fold is True else "pde",
                    f"its set-up refused: {exc}",
                    ("plain",),
                ) from exc
            if self.config.list1_fold is True:
                raise List1FoldUnsupportedError(
                    f"list1_fold=True, but the PDE-conforming near field fell back: {exc}"
                ) from exc
            self.fallback_reason = str(exc)
            logger.warning(
                "PDE-conforming near field falls back to the plain List 1 tables: %s",
                exc,
            )
            return False
        self.setup_s = time.perf_counter() - start
        return True

    @staticmethod
    def _check_common_compatibility(
        wrangler: Any,
        *,
        device_tree: Any,
        root_extent: float,
        dim: int,
        counts: np.ndarray,
        box_levels: np.ndarray,
        target_filter: Callable[[_ParsedPDEKernel], str | None] | None = None,
        check_custom_table_extent: bool = False,
    ) -> tuple[bool, str, list[_ParsedPDEKernel]]:
        """Run compatibility checks shared by Sumpy and FMMLib engines."""
        from volumential.fmm.pde_conforming.engine._base_setup import (
            _check_common_compatibility_impl,
        )

        return _check_common_compatibility_impl(
            wrangler,
            device_tree=device_tree,
            root_extent=root_extent,
            dim=dim,
            counts=counts,
            box_levels=box_levels,
            target_filter=target_filter,
            check_custom_table_extent=check_custom_table_extent,
        )

    def _check_node_projection(
        self,
        V_H: np.ndarray,
        P_H: np.ndarray,
        deg_H: int,
        *,
        n_basis_cols: int | None = None,
    ) -> None:
        """Record rank and Lebesgue constant of ``V_H P_H``; reject an unstable one."""
        from volumential.fmm.pde_conforming.engine._base_setup import (
            _check_node_projection_impl,
        )

        return _check_node_projection_impl(
            self,
            V_H,
            P_H,
            deg_H,
            n_basis_cols=n_basis_cols,
        )

    def _resolve_precision_state(
        self, dtype: np.dtype, q: int, queue: cl.CommandQueue
    ) -> None:
        """Resolve per-stage dtypes and populate ``precision_report`` and dtype attributes."""
        from volumential.fmm.pde_conforming.engine._base_setup import (
            _resolve_precision_state_impl,
        )

        return _resolve_precision_state_impl(self, dtype, q, queue)

    def _build_per_kernel_raw_plans(
        self,
        target_kernels: list[Any],
        *,
        device_tree: Any,
        root_extent: float,
        n_q: int,
        raw_counts: np.ndarray,
        box_centers_host: np.ndarray,
        box_levels_host: np.ndarray,
        box_starts_tgt_host: np.ndarray,
        trav_tboxes_host: np.ndarray,
        trav_nstarts_host: np.ndarray,
        trav_nlists_host: np.ndarray,
        nlists_dev: pyopencl.array.Array,
        engine_name: str,
    ) -> list[tuple[list[Any], Any, Callable[[int, int], np.ndarray], Any, List1CanonicalCSRPlan, bool]]:
        """Validate tables and construct canonical List 1 CSR plans for each target kernel."""
        from volumential.fmm.pde_conforming.engine._base_setup import (
            _build_per_kernel_raw_plans_impl,
        )

        return _build_per_kernel_raw_plans_impl(
            self,
            target_kernels,
            device_tree=device_tree,
            root_extent=root_extent,
            n_q=n_q,
            raw_counts=raw_counts,
            box_centers_host=box_centers_host,
            box_levels_host=box_levels_host,
            box_starts_tgt_host=box_starts_tgt_host,
            trav_tboxes_host=trav_tboxes_host,
            trav_nstarts_host=trav_nstarts_host,
            trav_nlists_host=trav_nlists_host,
            nlists_dev=nlists_dev,
            engine_name=engine_name,
        )

    def _fold_and_pack_octant(
        self,
        mat: np.ndarray,
        col_parities: list[int],
        dtype: np.dtype,
        *,
        oct_meta: _OctantButterflyMeta | None = None,
        verify_tol: float = 1e-11,
    ) -> _ParitySparseMatrixDev:
        """Fold *mat* into positive-octant parity sectors and pack to device."""
        from volumential.fmm.pde_conforming.engine._base_setup import (
            _fold_and_pack_octant_impl,
        )

        return _fold_and_pack_octant_impl(
            self,
            mat,
            col_parities,
            dtype,
            oct_meta=oct_meta,
            verify_tol=verify_tol,
        )

    def _probe_sumpy_e2p_basis(
        self,
        actx: Any,
        loc_exp: Any,
        out_knl: Any,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        *,
        dim: int,
        col_indices: list[int] | None = None,
        probe_dtype: Any,
        out_dtype: np.dtype[Any],
    ) -> np.ndarray:
        """Evaluate or probe Sumpy ``E2PFromSingleBox`` on a box of extent *b_ext*."""
        from volumential.fmm.pde_conforming.engine._base_setup import (
            _probe_sumpy_e2p_basis_impl,
        )

        return _probe_sumpy_e2p_basis_impl(
            self,
            actx,
            loc_exp,
            out_knl,
            pts_c_unit,
            b_ext,
            rscale,
            dim=dim,
            col_indices=col_indices,
            probe_dtype=probe_dtype,
            out_dtype=out_dtype,
        )

    def _build_target_kernel_state(
        self,
        pk: _ParsedPDEKernel,
        raw_entry: tuple[list[Any], Any, Callable[[int, int], np.ndarray], Any, List1CanonicalCSRPlan, bool],
        *,
        dim: int,
        q: int,
        n_q: int,
        n_src: int,
        n_tgt_H: int,
        root_extent: float,
        inv_scale_factor: float,
        is_homogeneous: bool,
        src_raw_par: list[int],
        oct_meta: _OctantButterflyMeta,
        tbox_levels: np.ndarray,
        tbox_ext: np.ndarray,
        active_tgt_levels: list[int],
        c_to_tbl: np.ndarray,
        w_c_unit: np.ndarray,
        sw_tbl: np.ndarray,
        V_src: np.ndarray,
        V_H_base_unit: np.ndarray | None,
        P_H_base_unit: np.ndarray | None,
        P_H_base_by_lev: dict[int, np.ndarray],
        R_H_base_unit: np.ndarray | None,
        R_H_base_by_lev: dict[int, np.ndarray],
        S_up_unit_by_alpha: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]],
        S_up_lev_by_alpha: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]],
        use_svd_attempt: bool,
        svd_tol: float | None = None,
        use_orbit_resident: bool = False,
        modes_src_act: Sequence[tuple[int, ...]] | None = None,
        tgt_parities: Sequence[int] | None = None,
        tgt_perm_mats_unit: Sequence[np.ndarray | None] | None = None,
        tgt_perm_mats_by_lev: dict[int, Sequence[np.ndarray | None]] | None = None,
    ) -> tuple[_TargetKernelState, int, int, int]:
        """Build compressed List 1 and ``S_up`` state for a single target kernel."""
        from volumential.fmm.pde_conforming.engine._base_setup import (
            _build_target_kernel_state_impl,
        )

        return _build_target_kernel_state_impl(
            self,
            pk,
            raw_entry,
            dim=dim,
            q=q,
            n_q=n_q,
            n_src=n_src,
            n_tgt_H=n_tgt_H,
            root_extent=root_extent,
            inv_scale_factor=inv_scale_factor,
            is_homogeneous=is_homogeneous,
            src_raw_par=src_raw_par,
            oct_meta=oct_meta,
            tbox_levels=tbox_levels,
            tbox_ext=tbox_ext,
            active_tgt_levels=active_tgt_levels,
            c_to_tbl=c_to_tbl,
            w_c_unit=w_c_unit,
            sw_tbl=sw_tbl,
            V_src=V_src,
            V_H_base_unit=V_H_base_unit,
            P_H_base_unit=P_H_base_unit,
            P_H_base_by_lev=P_H_base_by_lev,
            R_H_base_unit=R_H_base_unit,
            R_H_base_by_lev=R_H_base_by_lev,
            S_up_unit_by_alpha=S_up_unit_by_alpha,
            S_up_lev_by_alpha=S_up_lev_by_alpha,
            use_svd_attempt=use_svd_attempt,
            svd_tol=svd_tol,
            use_orbit_resident=use_orbit_resident,
            modes_src_act=modes_src_act,
            tgt_parities=tgt_parities,
            tgt_perm_mats_unit=tgt_perm_mats_unit,
            tgt_perm_mats_by_lev=tgt_perm_mats_by_lev,
        )

    def _setup_common(
        self,
        *,
        device_tree: Any,
        root_extent: float,
        nsources: int,
        dim: int,
        dtype: np.dtype,
        inv_scale_factor: float,
        raw_counts: np.ndarray,
        box_centers_host: np.ndarray,
        box_levels_host: np.ndarray,
        box_starts_tgt_host: np.ndarray,
        box_starts_src_host: np.ndarray,
        trav_tboxes_host: np.ndarray,
        trav_nstarts_host: np.ndarray,
        trav_nlists_host: np.ndarray,
        nlists_dev: pyopencl.array.Array,
        probe_conforming_basis: Callable[
            [Any, Any, np.ndarray, int, int, float | None, int | None], np.ndarray
        ],
        engine_name: str,
    ) -> dict[str, Any]:
        """Build shared geometry, Chebyshev/bubble bases, ``H_{deg_H}``, and List 1 state."""
        from volumential.fmm.pde_conforming.engine._base_setup import (
            _setup_common_impl,
        )

        return _setup_common_impl(
            self,
            device_tree=device_tree,
            root_extent=root_extent,
            nsources=nsources,
            dim=dim,
            dtype=dtype,
            inv_scale_factor=inv_scale_factor,
            raw_counts=raw_counts,
            box_centers_host=box_centers_host,
            box_levels_host=box_levels_host,
            box_starts_tgt_host=box_starts_tgt_host,
            box_starts_src_host=box_starts_src_host,
            trav_tboxes_host=trav_tboxes_host,
            trav_nstarts_host=trav_nstarts_host,
            trav_nlists_host=trav_nlists_host,
            nlists_dev=nlists_dev,
            probe_conforming_basis=probe_conforming_basis,
            engine_name=engine_name,
        )

    @property
    def _inv_w_tree_host(self) -> np.ndarray:
        """Lazily materialized host inverse canonical GL weights (for FMMLib host checks)."""
        if self._inv_w_tree_host_cache is None:
            inv_w_tree = np.zeros(self._nsources, dtype=self.dtype)
            if self._act_inv_vol_host.size > 0:
                inv_w_tree[self._box_gidx_c_host] = (
                    self._act_inv_vol_host[:, None] * (1.0 / self._w_c_unit_host)[None, :]
                ).astype(self.dtype, copy=False)
            self._inv_w_tree_host_cache = inv_w_tree
        return self._inv_w_tree_host_cache

    def _get_box_range(self, n: int) -> pyopencl.array.Array:
        """Return cached ``arange(n, dtype=int32)`` slice on device."""
        n_int = int(n)
        sl = self._box_range_slices.get(n_int)
        if sl is None:
            if n_int > int(self._box_range_dev.size):
                _, cla = _require_pyopencl()
                self._box_range_dev = cla.to_device(
                    self.wrangler.queue, np.arange(n_int, dtype=np.int32)
                )
                self._box_range_slices.clear()
            sl = self._box_range_dev[:n_int]
            self._box_range_slices[n_int] = sl
        return sl

    def _build_l2p_level_box_cache(
        self,
        lev_tboxes: np.ndarray,
        tgt_lev_start_ibox: int,
        *,
        loc_ids_on_device: bool,
    ) -> tuple[pyopencl.array.Array, Any, pyopencl.array.Array | None]:
        """Build cached ``(tgt_pos_dev, loc_ids, tgt_gidx_lv_dev)`` for one L2P level."""
        _, cla = _require_pyopencl()
        queue = self.wrangler.queue
        tboxes = lev_tboxes.astype(np.int32)
        tgt_pos = self._box_to_tgt_pos[tboxes].astype(np.int32)
        valid = tgt_pos >= 0
        tboxes, tgt_pos = tboxes[valid], tgt_pos[valid]
        loc_ids = np.ascontiguousarray(tboxes - int(tgt_lev_start_ibox), dtype=np.int32)
        tgt_gidx_lv_dev = (
            None
            if self.is_homogeneous
            else cla.to_device(queue, _compact_index_array(self._tgt_gidx_c_host[tgt_pos]))
        )
        return (
            cla.to_device(queue, np.ascontiguousarray(tgt_pos)),
            cla.to_device(queue, loc_ids) if loc_ids_on_device else loc_ids,
            tgt_gidx_lv_dev,
        )

    def _get_box_range_host(self, n: int) -> np.ndarray:
        """Return cached host ``arange(n, dtype=int32)`` slice for Native-C."""
        n_int = int(n)
        sl = self._nc_box_range_slices.get(n_int)
        if sl is None:
            if self._nc_box_range_host is None or n_int > int(
                self._nc_box_range_host.size
            ):
                self._nc_box_range_host = np.arange(max(n_int, 1), dtype=np.int32)
                self._nc_box_range_slices.clear()
            sl = self._nc_box_range_host[:n_int]
            self._nc_box_range_slices[n_int] = sl
        return sl

    @property
    def _nc_calls(self) -> SolverCalls:
        """Arrays and calls that stay from one solve of the wrangler to the next."""
        return _nc_calls_impl(self)

    def _ensure_native_c_host_state(self) -> None:
        """Lazily mirror static device tables to host once for ``backend='loopty-c'``."""
        return _ensure_native_c_host_state_impl(self)

    def _encode_src_modes_native_c(
        self, values_tree_host: np.ndarray, *, is_weighted: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Host Native-C separable Chebyshev source encode with zero OpenCL launches."""
        return _encode_src_modes_native_c_impl(
            self,
            values_tree_host,
            is_weighted=is_weighted,
        )

    def _decode_u_H_to_pot_native_c(
        self,
        u_H_host: np.ndarray,
        pot_host: np.ndarray,
        *,
        accumulate: bool,
        extra_tail_by_lev: dict[
            int,
            tuple[np.ndarray, _ParitySparseMatrixDev, np.ndarray, np.ndarray | None],
        ]
        | None,
    ) -> None:
        """Decode ``u_H_host`` (plus optional tail) into ``pot_host`` in Native-C."""
        return _decode_u_H_to_pot_native_c_impl(
            self,
            u_H_host,
            pot_host,
            accumulate=accumulate,
            extra_tail_by_lev=extra_tail_by_lev,
        )

    def _eval_direct_target_native_c(
        self,
        st_idx: int,
        src_raw_host: np.ndarray,
        src_act_host: np.ndarray,
        pot_host: np.ndarray,
        *,
        defer_decode: bool,
    ) -> np.ndarray | None:
        """Evaluate online ``u_p`` + List 1 on host NumPy arrays in Native-C."""
        return _eval_direct_target_native_c_impl(
            self,
            st_idx,
            src_raw_host,
            src_act_host,
            pot_host,
            defer_decode=defer_decode,
        )

    def _encode_src_modes(
        self, values_tree_dev: pyopencl.array.Array, *, is_weighted: bool
    ) -> tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]:
        """Separable :math:`O(q^{d+1})` 1D Chebyshev transform returning ``(src_raw, src_act, evt)``."""
        return _encode_src_modes_impl(self, values_tree_dev, is_weighted=is_weighted)

    def _run_parity_matvec(
        self,
        x_dev: pyopencl.array.Array,
        pmat: _ParitySparseMatrixDev,
        out_dev: pyopencl.array.Array,
        *,
        n_boxes: int,
        src_idx_dev: pyopencl.array.Array | None = None,
        dst_idx_dev: pyopencl.array.Array | None = None,
        box_scale_dev: pyopencl.array.Array | None = None,
        out_scale_dev: pyopencl.array.Array | None = None,
        accumulate: bool = False,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        """Execute a parity-blocked CSR matvec via Loopty ``pde_parity_matvec*``."""
        return _run_parity_matvec_impl(
            self,
            x_dev,
            pmat,
            out_dev,
            n_boxes=n_boxes,
            src_idx_dev=src_idx_dev,
            dst_idx_dev=dst_idx_dev,
            box_scale_dev=box_scale_dev,
            out_scale_dev=out_scale_dev,
            accumulate=accumulate,
            wait_for=wait_for,
        )

    def _run_octant_butterfly_scatter(
        self,
        y_oct_dev: pyopencl.array.Array,
        pot_dev: pyopencl.array.Array,
        *,
        accumulate: bool,
        tgt_gidx_dev: pyopencl.array.Array | None = None,
        oct_meta: _OctantButterflyMeta | None = None,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        """Reconstruct ``q^d`` GL nodes from positive-octant parity sectors and scatter."""
        return _run_octant_butterfly_scatter_impl(
            self,
            y_oct_dev,
            pot_dev,
            accumulate=accumulate,
            tgt_gidx_dev=tgt_gidx_dev,
            oct_meta=oct_meta,
            wait_for=wait_for,
        )

    def _decode_u_H_to_pot(
        self,
        u_H: pyopencl.array.Array,
        pot_dev: pyopencl.array.Array,
        *,
        accumulate: bool,
        extra_tail_by_lev: dict[
            int, tuple[pyopencl.array.Array, _ParitySparseMatrixDev, pyopencl.array.Array, pyopencl.array.Array | None]
        ] | None,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Decode ``u_H (n_tboxes, n_tgt_H)`` (plus optional per-level tail) into ``pot_dev``."""
        return _decode_u_H_to_pot_impl(
            self,
            u_H,
            pot_dev,
            accumulate=accumulate,
            extra_tail_by_lev=extra_tail_by_lev,
            wait_for=wait_for,
        )

    def _decode_extra_tail(
        self,
        extra_tail_by_lev: dict[int, tuple[pyopencl.array.Array, _ParitySparseMatrixDev, pyopencl.array.Array, pyopencl.array.Array | None]],
        pot_dev: pyopencl.array.Array,
        oct_meta: _OctantButterflyMeta,
        *,
        dtype: np.dtype,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Decode standalone per-level octant tail contributions into *pot_dev*."""
        return _decode_extra_tail_impl(
            self,
            extra_tail_by_lev,
            pot_dev,
            oct_meta,
            dtype=dtype,
            wait_for=wait_for,
        )

    def _eval_direct_target(
        self,
        st: _TargetKernelState,
        src_raw_dev: pyopencl.array.Array,
        src_act_dev: pyopencl.array.Array,
        pot_dev: pyopencl.array.Array,
        *,
        defer_decode: bool,
        evt: cl.Event,
    ) -> tuple[pyopencl.array.Array | None, cl.Event]:
        """Evaluate online ``u_p`` + compressed List 1 CSR for one target kernel."""
        return _eval_direct_target_impl(
            self,
            st,
            src_raw_dev,
            src_act_dev,
            pot_dev,
            defer_decode=defer_decode,
            evt=evt,
        )

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers and release held pool VRAM."""
        self._pending_h_accum = None
        self._cached_src_raw = None
        self._cached_src_act = None
        self._pending_h_accum_batch = None
        self._cached_src_raw_batch = None
        self._cached_src_act_batch = None
        self._mem_pool.free_held()

    def _get_batch_box_indices(
        self, base_idx_dev: pyopencl.array.Array | None, n_boxes: int, n_rhs: int
    ) -> pyopencl.array.Array:
        """Expand box index map ``base_idx`` to interleaved ``(b, k) -> base_idx[b]*K + k``."""
        return _get_batch_box_indices_impl(self, base_idx_dev, n_boxes, n_rhs)

    def _get_batch_box_scales(
        self, base_scale_dev: pyopencl.array.Array, n_rhs: int
    ) -> pyopencl.array.Array:
        """Repeat per-box scale vector across ``n_rhs`` contiguous RHS slots."""
        return _get_batch_box_scales_impl(self, base_scale_dev, n_rhs)

    def _normalize_batch_rhs_input(
        self, arr: Any, *, rhs_axis: int
    ) -> tuple[pyopencl.array.Array, bool, bool]:
        """Normalize a 2D multi-RHS density array to contiguous ``(K, n_pts)`` on device."""
        return _normalize_batch_rhs_input_impl(self, arr, rhs_axis=rhs_axis)

    def _encode_src_modes_batch(
        self, values_kn_dev: pyopencl.array.Array, *, is_weighted: bool
    ) -> tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]:
        """Batched separable :math:`O(K q^{d+1})` Chebyshev encode returning ``(n_act, K, n_src)``."""
        return _encode_src_modes_batch_impl(
            self,
            values_kn_dev,
            is_weighted=is_weighted,
        )

    def _decode_u_H_to_pot_batch(
        self,
        u_H_batch: pyopencl.array.Array,
        pot_kn_dev: pyopencl.array.Array,
        *,
        accumulate: bool,
        extra_tail_by_lev: dict[
            int, tuple[pyopencl.array.Array, _ParitySparseMatrixDev, pyopencl.array.Array, pyopencl.array.Array | None]
        ]
        | None,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Decode batched ``u_H (n_tboxes, K, n_tgt_H)`` into ``pot_kn_dev (K, n_pts)``."""
        return _decode_u_H_to_pot_batch_impl(
            self,
            u_H_batch,
            pot_kn_dev,
            accumulate=accumulate,
            extra_tail_by_lev=extra_tail_by_lev,
            wait_for=wait_for,
        )

    def _eval_direct_target_batch(
        self,
        st: _TargetKernelState,
        src_raw_batch: pyopencl.array.Array,
        src_act_batch: pyopencl.array.Array,
        pot_kn_dev: pyopencl.array.Array,
        *,
        defer_decode: bool,
        evt: cl.Event,
    ) -> tuple[pyopencl.array.Array | None, cl.Event]:
        """Evaluate batched online ``u_p`` + orbit-resident/case List 1 for one target kernel."""
        return _eval_direct_target_batch_impl(
            self,
            st,
            src_raw_batch,
            src_act_batch,
            pot_kn_dev,
            defer_decode=defer_decode,
            evt=evt,
        )
