# SPDX-License-Identifier: MIT
"""Base PDE-conforming leaf-stage engine class."""

from __future__ import annotations

import time
from functools import partialmethod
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
    _fold_general_to_octant_matrix,
    _mask_cross_parity,
    _pack_parity_matrix,
    _ParitySparseMatrixDev,
    _residual_fold_tol,
    _sparsify_projected_matrix,
)
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_conforming.engine._base_eval import (
    _decode_extra_tail_impl,
    _decode_u_H_to_pot_impl,
    _encode_src_modes_impl,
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
from volumential.fmm.pde_conforming.engine._base_setup import (
    _build_per_kernel_raw_plans_impl,
    _build_target_kernel_state_impl,
    _check_common_compatibility_impl,
    _check_node_projection_impl,
    _fold_and_pack_octant_impl,
    _probe_sumpy_e2p_basis_impl,
    _resolve_precision_state_impl,
    _setup_common_impl,
)
from volumential.fmm.pde_conforming.engine._helpers import (
    _PDEConformingFallbackError,
    _require_pyopencl,
    logger,
)
from volumential.fmm.pde_conforming.kernels import _compact_index_array


if TYPE_CHECKING:
    import pyopencl.array


class BasePDEConformingEngine:
    """Shared PDE-conforming leaf-stage engine for Sumpy and FMMLib wranglers."""

    if TYPE_CHECKING:
        dim: int
        q: int
        n_q: int
        n_src: int
        n_src_raw: int
        n_tgt_H: int  # noqa: N815
        harm_deg: int
        n_target_kernels: int
        dtype: np.dtype[Any]
        far_dtype: np.dtype[Any]
        output_dtype: np.dtype[Any]
        wrangler_dtype: np.dtype[Any]
        is_homogeneous: bool
        plan: Any
        _nsources: int
        _act_inv_vol_host: Any
        _act_inv_vol_f64_dev: Any
        _box_gidx_c_host: Any
        _box_gidx_c_dev: Any
        _tgt_gidx_c_host: Any
        _tgt_gidx_c_dev: Any
        _w_c_unit: Any
        _w_c_unit_host: Any
        _inv_w_unit_f64_dev: Any
        _pts_c_unit: Any
        _V_src: Any
        _P_H_base_unit: Any
        _P_H_base_by_lev: Any
        _V_H_base_unit: Any
        _V_H_base_by_lev: Any
        _box_range_slices: Any
        _box_to_tgt_pos: Any
        _box_to_active: Any
        _oct_meta: Any
        _active_src_levels: Any
        _active_tgt_levels: Any
        _target_states: Any
        _parsed_tgts: Any

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        """Bind *wrangler* and *config* with a per-engine OpenCL memory pool."""
        self.wrangler, self.config = wrangler, config
        if getattr(wrangler, "queue", None) is not None:
            _require_pyopencl()
            import pyopencl.tools as cl_tools

            self._mem_pool: Any = cl_tools.MemoryPool(
                cl_tools.ImmediateAllocator(wrangler.queue)
            )
        else:
            self._mem_pool = None
        self._setup_done = self.uses_folded_list1 = self._nc_host_ready = False
        self.setup_s: float | None = None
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
        self._nc_scratch: Any = None
        self._nc_own_calls = SolverCalls()
        self._nc_box_range_host: np.ndarray | None = None
        self._nc_box_range_slices: dict[int, np.ndarray] = {}

    @property
    def list1_fold_bytes(self) -> int:
        """Bytes that the folded List 1 keeps next to the tables."""
        folds = [
            getattr(st.orbit_plan, "_list1_fold", None)
            for st in getattr(self, "_target_states", ())
        ]
        return sum(f.nbytes + f.device_bytes for f in folds if f is not None)

    @property
    def precision_trace(self) -> PrecisionTrace | None:
        """Return lightweight precision observability trace once setup runs."""
        if self.precision_report is None:
            return None
        fp64_b = (
            self.fp64_table_dense_bytes
            if self.fp64_table_dense_bytes > 0
            else getattr(self, "table_dense_bytes", None)
        )
        return PrecisionTrace(
            report=self.precision_report,
            table_bytes=getattr(self, "table_bytes", None),
            fp64_table_bytes=fp64_b,
            dynamic_range_safety_margin=self._last_safety_margin,
            fallback_reason=(
                self._last_precision_fallback_reason
                or self.precision_report.fallback_reason
            ),
        )

    def ensure_ready(self) -> bool:
        """Run the engine setup once; return ``False`` if it fell back."""
        if self.fallback_reason is not None:
            return False
        if self._setup_done:
            return True
        start = time.perf_counter()
        try:
            self._ensure_setup()  # type: ignore[attr-defined]
        except List1FoldUnsupportedError as exc:
            if self.config.allow_fallback:
                raise
            raise refuse_near_field_method(
                "folded_pde", str(exc), ("pde", "plain")
            ) from exc
        except _PDEConformingFallbackError as exc:
            if not self.config.allow_fallback:
                kind = "folded_pde" if self.config.list1_fold is True else "pde"
                raise refuse_near_field_method(
                    kind, f"its set-up refused: {exc}", ("plain",)
                ) from exc
            if self.config.list1_fold is True:
                raise List1FoldUnsupportedError(
                    "list1_fold=True, but the PDE-conforming near field "
                    f"fell back: {exc}"
                ) from exc
            self.fallback_reason = str(exc)
            logger.warning(
                "PDE-conforming near field falls back to the plain List 1 "
                "tables: %s",
                exc,
            )
            return False
        self.setup_s = time.perf_counter() - start
        return True

    @property
    def _inv_w_tree_host(self) -> np.ndarray:
        """Lazily materialized host inverse canonical GL weights."""
        if self._inv_w_tree_host_cache is None:
            inv_w = np.zeros(self._nsources, dtype=self.dtype)
            if self._act_inv_vol_host.size > 0:
                inv_w[self._box_gidx_c_host] = (
                    self._act_inv_vol_host[:, None]
                    * (1.0 / self._w_c_unit_host)[None, :]
                ).astype(self.dtype, copy=False)
            self._inv_w_tree_host_cache = inv_w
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
            sl = self._box_range_slices[n_int] = self._box_range_dev[:n_int]
        return sl

    def _build_l2p_level_box_cache(
        self, lev_tboxes: np.ndarray, tgt_lev_start_ibox: int, *,
        loc_ids_on_device: bool,
    ) -> tuple[pyopencl.array.Array, Any, pyopencl.array.Array | None]:
        """Build cached ``(tgt_pos_dev, loc_ids, tgt_gidx_lv_dev)`` for L2P."""
        _, cla = _require_pyopencl()
        queue = self.wrangler.queue
        tboxes = lev_tboxes.astype(np.int32)
        tgt_pos = self._box_to_tgt_pos[tboxes].astype(np.int32)
        valid = tgt_pos >= 0
        tboxes, tgt_pos = tboxes[valid], tgt_pos[valid]
        loc_ids = np.ascontiguousarray(
            tboxes - int(tgt_lev_start_ibox), dtype=np.int32
        )
        tgt_gidx_lv = (
            None if self.is_homogeneous
            else cla.to_device(
                queue, _compact_index_array(self._tgt_gidx_c_host[tgt_pos])
            )
        )
        return (
            cla.to_device(queue, np.ascontiguousarray(tgt_pos)),
            cla.to_device(queue, loc_ids) if loc_ids_on_device else loc_ids,
            tgt_gidx_lv,
        )

    def _get_box_range_host(self, n: int) -> np.ndarray:
        """Return cached host ``arange(n, dtype=int32)`` slice for Native-C."""
        n_int = int(n)
        sl = self._nc_box_range_slices.get(n_int)
        if sl is None:
            if (
                self._nc_box_range_host is None
                or n_int > int(self._nc_box_range_host.size)
            ):
                self._nc_box_range_host = np.arange(max(n_int, 1), dtype=np.int32)
                self._nc_box_range_slices.clear()
            sl = self._nc_box_range_slices[n_int] = self._nc_box_range_host[:n_int]
        return sl

    def _project_l2p_and_tail(
        self, p_h: np.ndarray, v_h: np.ndarray, v_loc: np.ndarray,
        w_c_unit: np.ndarray, *, n_copy: int | None = None,
        proj_dt: np.dtype[Any], pack_dt: np.dtype[Any], truncate: bool,
        h_par: list[int] | None = None, copy_pars: list[int] | None = None,
        rem_pars: list[int] | None = None,
    ) -> tuple[_ParitySparseMatrixDev, _ParitySparseMatrixDev | None]:
        """Project local basis *v_loc* into ``H_p`` and pack optional octant tail."""
        queue = self.wrangler.queue
        v_sub = v_loc if n_copy is None else v_loc[:, :n_copy]
        raw_d = p_h @ v_sub
        if h_par is not None and copy_pars is not None:
            raw_d = _mask_cross_parity(raw_d, h_par, copy_pars)
        d_k = _sparsify_projected_matrix(
            raw_d.astype(proj_dt, copy=False), v_h, w_c_unit, tol=1e-15
        )
        d_pmat = _pack_parity_matrix(queue, d_k.astype(pack_dt, copy=False), tol=0.0)
        tail_oct: _ParitySparseMatrixDev | None = None
        if not truncate and v_loc.size:
            m_rem = v_loc.copy()
            if n_copy is None:
                m_rem -= v_h @ d_k
            else:
                m_rem[:, :n_copy] -= v_h @ d_k
            max_v = max(float(np.max(np.abs(v_loc))), 1.0)
            if float(np.max(np.abs(m_rem))) > 1e-14 * max_v:
                if rem_pars is not None:
                    tail_oct = self._fold_and_pack_octant(
                        m_rem, rem_pars, pack_dt,
                        verify_tol=_residual_fold_tol(m_rem, v_loc, v_h, d_k),
                    )
                else:
                    m_oct = _fold_general_to_octant_matrix(m_rem, self._oct_meta)
                    tail_oct = _pack_parity_matrix(
                        queue, m_oct.astype(pack_dt), tol=0.0,
                        n_par_blocks=self._oct_meta.n_par,
                    )
        return d_pmat, tail_oct

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers and release held pool VRAM."""
        self._pending_h_accum = self._cached_src_raw = self._cached_src_act = None
        self._pending_h_accum_batch = None
        self._cached_src_raw_batch = self._cached_src_act_batch = None
        if self._mem_pool is not None:
            self._mem_pool.free_held()

    _check_common_compatibility = staticmethod(_check_common_compatibility_impl)
    _check_node_projection = _check_node_projection_impl
    _resolve_precision_state = _resolve_precision_state_impl
    _build_per_kernel_raw_plans = _build_per_kernel_raw_plans_impl
    _fold_and_pack_octant = _fold_and_pack_octant_impl
    _probe_sumpy_e2p_basis = _probe_sumpy_e2p_basis_impl
    _build_target_kernel_state = _build_target_kernel_state_impl
    _setup_common = _setup_common_impl
    _nc_calls = property(_nc_calls_impl)
    _ensure_native_c_host_state = _ensure_native_c_host_state_impl
    _encode_src_modes_native_c = _encode_src_modes_native_c_impl
    _decode_u_H_to_pot_native_c = _decode_u_H_to_pot_native_c_impl  # noqa: N815
    _eval_direct_target_native_c = _eval_direct_target_native_c_impl
    _encode_src_modes = _encode_src_modes_impl
    _encode_src_modes_batch = partialmethod(_encode_src_modes_impl, batched=True)
    _run_parity_matvec = _run_parity_matvec_impl
    _run_octant_butterfly_scatter = _run_octant_butterfly_scatter_impl
    _decode_u_H_to_pot = _decode_u_H_to_pot_impl  # noqa: N815
    _decode_u_H_to_pot_batch = partialmethod(  # noqa: N815
        _decode_u_H_to_pot_impl, batched=True
    )
    _decode_extra_tail = _decode_extra_tail_impl
    _eval_direct_target = _eval_direct_target_impl
    _eval_direct_target_batch = partialmethod(
        _eval_direct_target_impl, batched=True
    )
    _get_batch_box_indices = _get_batch_box_indices_impl
    _get_batch_box_scales = _get_batch_box_scales_impl
    _normalize_batch_rhs_input = _normalize_batch_rhs_input_impl
