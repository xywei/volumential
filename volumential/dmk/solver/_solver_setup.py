# SPDX-License-Identifier: MIT
"""Initialization, host/device maps, and proxy-shard storage for DMKBoxTreeSolver."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import (
    to_host,
)
from volumential._runtime.native_c_backend import (
    NativeCUnavailableError,
    native_c_available,
    normalize_cpu_backend,
)
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY,
    PrecisionPolicy,
    PrecisionReport,
    PrecisionTrace,
    device_has_native_fp16,
    device_supports_fp16,
    resolve_precision,
)
from volumential.dmk.ops import (
    dmk_fill_contiguous_leaf_weights,
    dmk_fill_uniform_leaf_gather,
)
from volumential.dmk.solver._device_cache import (
    _SMALL_TREE_LEAF_THRESHOLD,
    _cached_1d_transfer_mats,
    _cached_q_quad_1d,
    _ctx_dev_bucket,
    _detect_contiguous_slot_slice,
    _proxy_nodes_1d,
    _require_pyopencl,
    _require_pyopencl_tools,
    _upload_2d_with_t_cache,
    _upload_host,
)
from volumential.dmk.solver._plans import (
    DMKKernelProtocol,
    _build_leaf_gather_indices,
    _build_list1_leaf_pairs,
    _dedup_shared_parent_devs,
    _default_workspace_bytes,
    _normalize_kernel_eval,
    _OctantLevelMap,
    _PWSlabPlan,
    _resolve_plan_pw_grid,
    _resolve_plan_sigma,
    _try_build_leaf_gather_indices_device,
)
from volumential.dmk.splitting import DMKPlanSpec


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class _DMKSolverSetupBase:
    """Setup, cached topology maps, and proxy-shard management for DMKBoxTreeSolver.
    """

    def __init__(
        self,
        queue: cl.CommandQueue | None,
        tree: Any,
        kernel: DMKKernelProtocol,
        plan: DMKPlanSpec,
        *,
        trav: Any | None = None,
        q_order: int | None = None,
        n_proxy: int | None = None,
        transform: str = "auto",
        local_evaluator: Callable[..., Any] | None = None,
        exclude_self: bool = True,
        volume_projection: bool = False,
        dtype: np.dtype | type = np.float64,
        precision: str | None = None,
        precision_policy: PrecisionPolicy | None = None,
        return_work_dtype: bool = False,
        trace_precision: bool = False,
        max_workspace_bytes: int | None = None,
        backend: str | None = None,
        use_native_c: bool = False,
    ) -> None:
        self.backend = normalize_cpu_backend(backend, use_native_c=use_native_c)
        if self.backend == "loopty-c" and not native_c_available():
            raise NativeCUnavailableError(
                "DMKBoxTreeSolver(backend='loopty-c') requires a working C99 "
                "compiler; "
                "install gcc/clang or use backend='opencl'."
            )
        if self.backend == "opencl":
            cl, cla = _require_pyopencl()
            cl_tools = _require_pyopencl_tools()
            if queue is None:
                raise ValueError(
                    "DMKBoxTreeSolver(backend='opencl') requires an OpenCL command "
                    "queue; "
                    "pass queue=... or use backend='loopty-c'."
                )
        elif queue is not None:
            cl, cla = _require_pyopencl()
            cl_tools = _require_pyopencl_tools()
        else:
            cl = cla = cl_tools = None
        self.queue: Any = queue
        self.tree = tree
        self.trav = trav
        self.kernel = kernel
        self.plan = plan
        self.transform = transform
        self.local_evaluator = local_evaluator
        self.exclude_self = bool(exclude_self)
        self.volume_projection = bool(volume_projection)
        self.return_work_dtype = bool(return_work_dtype)
        self.trace_precision = bool(trace_precision)
        self.precision_policy: PrecisionPolicy = (
            DEFAULT_PRECISION_POLICY
            if precision_policy is None
            else precision_policy
        )
        self.last_precision_trace: PrecisionTrace | None = None
        self._last_safety_margin: float | None = None
        self._fp64_trace_ref_solver: Any | None = None
        self._fp32_fallback_solver: Any | None = None
        self._user_max_workspace_bytes = max_workspace_bytes

        if max_workspace_bytes is None:
            resolved_ws = _default_workspace_bytes(queue)
        else:
            if int(max_workspace_bytes) < 1:
                raise ValueError(
                    f"max_workspace_bytes must be >= 1, got {max_workspace_bytes!r}"
                )
            resolved_ws = int(max_workspace_bytes)
        if queue is not None:
            assert cl is not None and cl_tools is not None
            if bool(
                getattr(queue, "properties", 0)
                & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE
            ):
                raise ValueError(
                    "DMKBoxTreeSolver requires an in-order OpenCL command queue "
                    "(OUT_OF_ORDER_EXEC_MODE_ENABLE is not supported with "
                    "ImmediateAllocator)"
                )
            self._mem_pool: Any = cl_tools.MemoryPool(
                cl_tools.ImmediateAllocator(queue)
            )
        else:
            self._mem_pool = None
        self.max_workspace_bytes = resolved_ws

        self.dim = int(kernel.dim)
        self.n_in = int(kernel.n_in)
        self.n_out = int(kernel.n_out)
        self.is_complex = bool(kernel.is_complex)

        legacy_dt = None
        if precision is None:
            legacy_dt = np.dtype(dtype)
            if legacy_dt not in (np.dtype(np.float32), np.dtype(np.float64)):
                raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        cl_dev = getattr(queue, "device", None)
        has_fp16 = (
            device_has_native_fp16(cl_dev, backend=self.backend)
            if precision == "auto"
            else device_supports_fp16(cl_dev)
        )
        self.precision_report: PrecisionReport = resolve_precision(
            precision,
            eps=float(getattr(plan, "eps", 1e-7)),
            has_fp16=has_fp16,
            dtype=legacy_dt,
            is_complex=self.is_complex,
            policy=self.precision_policy,
        )
        self.precision_mode = self.precision_report.resolved
        self.real_dtype = self.precision_report.work_real_dtype
        self.complex_dtype = self.precision_report.work_complex_dtype
        self.proxy_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        self.output_accum_dtype = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed"
            else self.proxy_dtype
        )
        self._use_fp16_storage = (
            self.precision_mode == "fp16" and not self.is_complex
        )
        self._root_slot_dev: Any = (
            np.zeros(1, dtype=np.int32)
            if queue is None
            else cla.to_device(queue, np.zeros(1, dtype=np.int32))
        )

        self.root_extent = float(tree.root_extent)
        box_levels = to_host(queue, tree.box_levels).astype(np.int32)
        n_boxes = int(box_levels.size)
        box_centers = to_host(queue, tree.box_centers)[:, :n_boxes].astype(
            np.float64
        )
        box_child_ids = to_host(queue, tree.box_child_ids)[:, :n_boxes].astype(
            np.int32
        )
        box_source_starts = to_host(queue, tree.box_source_starts).astype(np.int64)
        box_source_counts = to_host(queue, tree.box_source_counts_nonchild).astype(
            np.int32
        )
        if box_centers.shape[0] != self.dim:
            raise ValueError(
                f"tree dimension {box_centers.shape[0]} != kernel.dim {self.dim}"
            )

        self.n_boxes = n_boxes
        self.max_level = int(np.max(box_levels)) if n_boxes > 0 else 0
        self.box_levels_host = box_levels
        self.box_centers_host = box_centers
        self.is_leaf_host = np.all(box_child_ids == 0, axis=0)
        self.leaf_boxes_host = np.flatnonzero(self.is_leaf_host).astype(np.int32)
        self.n_leaves = int(self.leaf_boxes_host.size)

        self._tree_sources_host_cache: np.ndarray | None = None
        self._user_source_ids_host_cache: np.ndarray | None = None
        self._sorted_target_ids_host_cache: np.ndarray | None = None
        self.n_pts = int(getattr(tree, "nsources", len(tree.sources[0])))

        if q_order is None:
            if self.n_leaves == 0:
                raise ValueError("tree has no leaf boxes")
            n_q0 = int(box_source_counts[self.leaf_boxes_host[0]])
            q_guess = round(n_q0 ** (1.0 / self.dim))
            if q_guess**self.dim != n_q0:
                raise ValueError(
                    f"leaf point count {n_q0} is not a {self.dim}D tensor power; "
                    "pass q_order explicitly"
                )
            q_order = q_guess
        self.q_order = int(q_order)
        self.n_q = self.q_order**self.dim
        self._leaf_idx_dtype = np.dtype(
            np.int32 if self.n_pts < (1 << 31) else np.int64
        )

        q_nodes_1d, q_weights_1d = _cached_q_quad_1d(self.q_order)
        self._leaf_gather_idx_host_cache: np.ndarray | None = None
        self._leaf_gather_idx_dev_cache: pyopencl.array.Array | None = None
        self._uniform_leaf_meta = _try_build_leaf_gather_indices_device(
            queue,
            tree,
            self.leaf_boxes_host,
            box_centers,
            box_levels,
            box_source_starts,
            box_source_counts,
            self.root_extent,
            q_nodes_1d,
            n_pts=self.n_pts,
            idx_dtype=self._leaf_idx_dtype,
            transform=self.transform,
        )
        if self._uniform_leaf_meta is None:
            self._leaf_gather_idx_host_cache = _build_leaf_gather_indices(
                self.tree_sources_host,
                self.leaf_boxes_host,
                box_centers,
                box_levels,
                box_source_starts,
                box_source_counts,
                self.root_extent,
                q_nodes_1d,
            )
        self._user_source_ids_dev_cache: pyopencl.array.Array | None = None
        self._sorted_target_ids_dev_cache: pyopencl.array.Array | None = None
        self.leaf_boxes_dev = _upload_host(queue, self.leaf_boxes_host)

        self.sigma_levels: list[float] = [
            _resolve_plan_sigma(plan, lev, self.root_extent * (0.5**lev))
            for lev in range(self.max_level + 1)
        ]

        self.n_proxy = int(
            self._select_n_proxy(kernel, plan) if n_proxy is None else n_proxy
        )
        self.proxy_basis = "chebyshev"
        self.proxy_nodes_host = _proxy_nodes_1d(self.n_proxy, self.proxy_basis)

        self._init_1d_transfer_mats(queue, q_weights_1d, box_levels)

        self.root_pw_plan = self._build_root_pw_plan(queue, self.proxy_nodes_host)
        raw_diff_plans = [
            self._build_diff_pw_plan(queue, lev, self.proxy_nodes_host)
            for lev in range(self.max_level)
        ]

        needs_proxy = (~self.is_leaf_host).copy()
        if self.n_boxes > 0:
            needs_proxy[0] = True
        for lp_plan in raw_diff_plans:
            if lp_plan.n_active > 0:
                needs_proxy[lp_plan.active_boxes_host] = True

        self.proxy_boxes_host = np.flatnonzero(needs_proxy).astype(np.int32)
        self.n_proxy_boxes = int(self.proxy_boxes_host.size)
        box_to_proxy_slot = np.full(self.n_boxes, -1, dtype=np.int32)
        box_to_proxy_slot[self.proxy_boxes_host] = np.arange(
            self.n_proxy_boxes, dtype=np.int32
        )
        self.box_to_proxy_slot_host = box_to_proxy_slot

        self._init_octant_and_leaf_maps(
            queue, box_levels, box_centers, box_child_ids, box_to_proxy_slot
        )
        self._init_proxy_shards(queue)

        if self._user_max_workspace_bytes is None and queue is not None:
            assert cl is not None
            dev = getattr(queue, "device", None)
            if dev is not None and bool(dev.type & cl.device_type.GPU):
                gmem = int(getattr(dev, "global_mem_size", 0))
                if gmem > 0:
                    headroom = int(
                        0.85 * gmem
                    ) - self._estimate_persistent_device_bytes(raw_diff_plans)
                    if headroom < self.max_workspace_bytes:
                        self.max_workspace_bytes = max(
                            1 << 20, int(0.8 * max(0, headroom))
                        )

        self.diff_pw_plans: list[Any] = [
            self._finalize_pw_plan(queue, lp_plan, box_to_proxy_slot)
            for lp_plan in raw_diff_plans
        ]

        w_zero = [self.root_pw_plan.zero_val_host.copy()]
        for lev in range(self.max_level):
            w_zero.append(w_zero[-1] + self.diff_pw_plans[lev].zero_val_host)
        self.w_smooth_at_zero: list[np.ndarray] = w_zero

        self._list1_leaf_pairs_cache: list[tuple[int, int]] | None = (
            None
            if self.local_evaluator is not None
            else _build_list1_leaf_pairs(
                self.leaf_boxes_host,
                box_centers,
                box_levels,
                self.root_extent,
                trav,
                queue=queue,
            )
        )

    def _select_n_proxy(self, kernel: DMKKernelProtocol, plan: DMKPlanSpec) -> int:
        """Select minimal Chebyshev proxy order satisfying the plan's accuracy
        tolerance.
        """
        import scipy.special as sp

        from volumential.dmk.kernels import DMKKernel

        use_radial_env = isinstance(kernel, DMKKernel)
        level_profiles: list[tuple[np.ndarray, np.ndarray]] = []

        def _add_profile(
            b_ext: float,
            k1: np.ndarray,
            eval_fn: Callable[[tuple[np.ndarray, ...]], np.ndarray],
        ) -> None:
            k_pos = np.abs(k1[k1 >= 0.0])
            if use_radial_env:
                kg = tuple(
                    k_pos if a == 0 else np.zeros_like(k_pos)
                    for a in range(self.dim)
                )
                s_raw = _normalize_kernel_eval(
                    eval_fn(kg), self.n_out, self.n_in, (k_pos.size,)
                )
                s_env = np.max(np.abs(s_raw), axis=(0, 1))
                env = s_env / max(
                    float(np.max(s_env)) if s_env.size else 1.0, 1e-300
                )
            else:
                env = np.ones_like(k_pos)
            level_profiles.append((0.5 * b_ext * k_pos, env))

        b0 = float(self.root_extent)
        k1_r, _, win_r = _resolve_plan_pw_grid(plan, self.dim, 0, b0, is_root=True)
        _add_profile(
            b0,
            k1_r,
            lambda kg: kernel.eval_root_fourier(kg, self.sigma_levels[0], win_r),
        )

        for lev in range(min(self.max_level, len(plan.diff_levels))):
            b_l = self.root_extent * (0.5**lev)
            k1_l, _, _ = _resolve_plan_pw_grid(
                plan, self.dim, lev, b_l, is_root=False
            )
            sf_l, sc_l = self.sigma_levels[lev + 1], self.sigma_levels[lev]
            _add_profile(
                b_l,
                k1_l,
                lambda kg, _sf=sf_l, _sc=sc_l: kernel.eval_diff_fourier(
                    kg, _sf, _sc
                ),
            )

        lo = max(self.q_order, 4)
        proxy_tol = float(plan.eps) / (20.0 * self.dim)
        nonempty = [(om, env) for om, env in level_profiles if om.size > 0]
        if not nonempty:
            return lo

        def _ok(p_val: int) -> bool:
            return all(
                float(np.max(2.0 * np.abs(sp.jv(p_val, om)) * env)) <= proxy_tol
                for om, env in nonempty
            )

        if _ok(lo):
            return lo
        hi = lo
        while hi < 512 and not _ok(hi):
            lo = hi
            hi = min(512, hi * 2)
        if hi == 512 and not _ok(512):
            return 512
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _ok(mid):
                hi = mid
            else:
                lo = mid
        return hi

    def _init_1d_transfer_mats(
        self,
        queue: cl.CommandQueue | None,
        q_weights_1d: np.ndarray,
        box_levels: np.ndarray,
    ) -> None:
        """Upload cached 1D P2Proxy/Proxy2P/Refine/Coarsen/L2P/P2L matrices and GL
        weights.
        """
        if queue is None:
            m_p2p_f64, m_p2q_f64, m_ref_f64, m_coa_f64, m_l2p_f64, m_p2l_f64 = (
                _cached_1d_transfer_mats(
                    self.q_order,
                    self.n_proxy,
                    self.proxy_basis,
                    self.volume_projection,
                )
            )
            dt = self.real_dtype
            m_p2p_dev: Any = np.ascontiguousarray(m_p2p_f64, dtype=dt)
            m_p2q_dev: Any = np.ascontiguousarray(m_p2q_f64, dtype=dt)
            m_ref: list[Any] = [np.ascontiguousarray(m, dtype=dt) for m in m_ref_f64]
            m_coa: list[Any] = [np.ascontiguousarray(m, dtype=dt) for m in m_coa_f64]
            m_l2p: list[Any] = [np.ascontiguousarray(m, dtype=dt) for m in m_l2p_f64]
            m_p2l: list[Any] = [np.ascontiguousarray(m, dtype=dt) for m in m_p2l_f64]
            self._m_ref_stack_dev: Any = np.ascontiguousarray(
                np.vstack(m_ref_f64), dtype=dt
            )
            self._m_coa_stack_dev: Any = np.ascontiguousarray(
                np.hstack(m_coa_f64), dtype=dt
            )
            self._m_l2p_stack_dev: Any = np.ascontiguousarray(
                np.hstack(m_l2p_f64), dtype=dt
            )
            self._m_p2l_stack_dev: Any = np.ascontiguousarray(
                np.vstack(m_p2l_f64), dtype=dt
            )
        else:
            bucket = _ctx_dev_bucket(queue)
            t_key = (
                "transfer_1d",
                self.q_order,
                self.n_proxy,
                self.proxy_basis,
                self.volume_projection,
                self.real_dtype.str,
            )
            cached = bucket.get(t_key)
            if cached is None:
                m_p2p_f64, m_p2q_f64, m_ref_f64, m_coa_f64, m_l2p_f64, m_p2l_f64 = (
                    _cached_1d_transfer_mats(
                        self.q_order,
                        self.n_proxy,
                        self.proxy_basis,
                        self.volume_projection,
                    )
                )
                dt = self.real_dtype
                m_ref_stack = np.ascontiguousarray(np.vstack(m_ref_f64), dtype=dt)
                m_coa_stack = np.ascontiguousarray(np.hstack(m_coa_f64), dtype=dt)
                m_l2p_stack = np.ascontiguousarray(np.hstack(m_l2p_f64), dtype=dt)
                m_p2l_stack = np.ascontiguousarray(np.vstack(m_p2l_f64), dtype=dt)
                cached = (
                    _upload_2d_with_t_cache(
                        queue, np.ascontiguousarray(m_p2p_f64, dtype=dt)
                    ),
                    _upload_2d_with_t_cache(
                        queue, np.ascontiguousarray(m_p2q_f64, dtype=dt)
                    ),
                    tuple(
                        _upload_2d_with_t_cache(
                            queue, np.ascontiguousarray(m, dtype=dt)
                        )
                        for m in m_ref_f64
                    ),
                    tuple(
                        _upload_2d_with_t_cache(
                            queue, np.ascontiguousarray(m, dtype=dt)
                        )
                        for m in m_coa_f64
                    ),
                    tuple(
                        _upload_2d_with_t_cache(
                            queue, np.ascontiguousarray(m, dtype=dt)
                        )
                        for m in m_l2p_f64
                    ),
                    tuple(
                        _upload_2d_with_t_cache(
                            queue, np.ascontiguousarray(m, dtype=dt)
                        )
                        for m in m_p2l_f64
                    ),
                    _upload_2d_with_t_cache(queue, m_ref_stack),
                    _upload_2d_with_t_cache(queue, m_coa_stack),
                    _upload_2d_with_t_cache(queue, m_l2p_stack),
                    _upload_2d_with_t_cache(queue, m_p2l_stack),
                )
                bucket[t_key] = cached

            m_p2p_dev = cached[0].with_queue(queue)
            m_p2q_dev = cached[1].with_queue(queue)
            m_ref = [m.with_queue(queue) for m in cached[2]]
            m_coa = [m.with_queue(queue) for m in cached[3]]
            m_l2p = [m.with_queue(queue) for m in cached[4]]
            m_p2l = [m.with_queue(queue) for m in cached[5]]
            self._m_ref_stack_dev = cached[6].with_queue(queue)
            self._m_coa_stack_dev = cached[7].with_queue(queue)
            self._m_l2p_stack_dev = cached[8].with_queue(queue)
            self._m_p2l_stack_dev = cached[9].with_queue(queue)

        self.p2proxy_mats_dev = tuple([m_p2p_dev] * self.dim)
        self.proxy2p_mats_dev = tuple([m_p2q_dev] * self.dim)

        n_octants = 1 << self.dim
        self.parent2child_mats_dev = tuple(
            tuple(m_ref[(s >> ax) & 1] for ax in range(self.dim))
            for s in range(n_octants)
        )
        self.proxy2parent_mats_dev = tuple(
            tuple(m_coa[(s >> ax) & 1] for ax in range(self.dim))
            for s in range(n_octants)
        )
        self.leaf2parent_mats_dev = tuple(
            tuple(m_l2p[(s >> ax) & 1] for ax in range(self.dim))
            for s in range(n_octants)
        )
        self.parent2leaf_mats_dev = tuple(
            tuple(m_p2l[(s >> ax) & 1] for ax in range(self.dim))
            for s in range(n_octants)
        )

        self._default_gl_weights_tree_dev: pyopencl.array.Array | None = None
        if self.volume_projection:
            w_nd_unit = q_weights_1d
            for _ in range(self.dim - 1):
                w_nd_unit = np.multiply.outer(w_nd_unit, q_weights_1d)
            w_nd_flat = w_nd_unit.ravel()
            leaf_scales = (
                0.5
                * self.root_extent
                * np.exp2(-box_levels[self.leaf_boxes_host].astype(np.float64))
            ) ** self.dim
            if self._uniform_leaf_meta is not None:
                _, inv_perm0, leaf_blocks, _ = self._uniform_leaf_meta
                dfs_scales = np.empty(self.n_leaves, dtype=self.real_dtype)
                dfs_scales[leaf_blocks] = leaf_scales.astype(
                    self.real_dtype, copy=False
                )
                w_raw = np.ascontiguousarray(
                    w_nd_flat[inv_perm0], dtype=self.real_dtype
                )
                if self.n_leaves < _SMALL_TREE_LEAF_THRESHOLD:
                    w_tree_h = np.ascontiguousarray(
                        (dfs_scales[:, None] * w_raw[None, :]).ravel(),
                        dtype=self.real_dtype,
                    )
                    self._default_gl_weights_tree_dev = _upload_host(queue, w_tree_h)
                else:
                    self._default_gl_weights_tree_dev, _ = (
                        dmk_fill_contiguous_leaf_weights(
                            queue,
                            _upload_host(queue, dfs_scales),
                            _upload_host(queue, w_raw),
                            transform=self.transform,
                        )
                    )
            else:
                w_tree_host = np.zeros(self.n_pts, dtype=self.real_dtype)
                w_tree_host[self.leaf_gather_idx_host] = (
                    leaf_scales[:, None] * w_nd_flat[None, :]
                ).astype(self.real_dtype)
                self._default_gl_weights_tree_dev = _upload_host(queue, w_tree_host)

    def _slice_leaf_gather_dev(
        self, queue: cl.CommandQueue, pos_arr: np.ndarray
    ) -> pyopencl.array.Array:
        """Build device ``(len(pos_arr), n_q)`` leaf gather indices (NumPy fast path
        for small slices).
        """
        if self._uniform_leaf_meta is not None:
            perm0, _, _, begs = self._uniform_leaf_meta
            begs_sub = begs[pos_arr]
            if pos_arr.size < _SMALL_TREE_LEAF_THRESHOLD:
                return _upload_host(
                    queue,
                    np.ascontiguousarray(
                        begs_sub[:, None] + perm0[None, :],
                        dtype=self._leaf_idx_dtype,
                    ),
                )
            sub_dev, _ = dmk_fill_uniform_leaf_gather(
                queue,
                _upload_host(
                    queue, np.ascontiguousarray(begs_sub, dtype=self._leaf_idx_dtype)
                ),
                _upload_host(
                    queue, np.ascontiguousarray(perm0, dtype=self._leaf_idx_dtype)
                ),
                idx_dtype=self._leaf_idx_dtype,
                transform=self.transform,
            )
            return sub_dev
        return _upload_host(
            queue,
            np.ascontiguousarray(
                self.leaf_gather_idx_host[pos_arr], dtype=self._leaf_idx_dtype
            ),
        )

    def _init_octant_and_leaf_maps(
        self,
        queue: cl.CommandQueue,
        box_levels: np.ndarray,
        box_centers: np.ndarray,
        box_child_ids: np.ndarray,
        box_to_proxy_slot: np.ndarray,
    ) -> None:
        """Build per-level octant child/parent index maps and stored/streamed leaf
        partitions.
        """
        n_octants = 1 << self.dim
        child_parent_host = np.full(self.n_boxes, -1, dtype=np.int32)
        child_octant_host = np.full(self.n_boxes, -1, dtype=np.int32)
        self.octant_levels: list[Any] = []

        for lev in range(1, self.max_level + 1):
            parents_at_prev = np.flatnonzero(
                (box_levels == lev - 1) & (~self.is_leaf_host)
            ).astype(np.int32, copy=False)
            if parents_at_prev.size == 0:
                continue
            cids = box_child_ids[:, parents_at_prev]
            valid = cids != 0
            if not bool(np.any(valid)):
                continue
            v_cids = cids[valid]
            v_pids = np.broadcast_to(parents_at_prev[None, :], cids.shape)[valid]
            v_slots = np.zeros(v_cids.size, dtype=np.int32)
            for ax in range(self.dim):
                v_slots |= (
                    box_centers[ax, v_cids] > box_centers[ax, v_pids]
                ).astype(np.int32) << ax
            child_parent_host[v_cids] = v_pids
            child_octant_host[v_cids] = v_slots

            v_cslots = box_to_proxy_slot[v_cids]
            keep = v_cslots >= 0
            if not bool(np.any(keep)):
                continue
            kp_slots, kp_cslots = v_slots[keep], v_cslots[keep]
            kp_pslots = box_to_proxy_slot[v_pids[keep]]
            slot_ch_dev: list[pyopencl.array.Array | None] = []
            slot_ch_host: list[np.ndarray | None] = []
            slot_pa_dev: list[pyopencl.array.Array | None] = []
            slot_pa_host: list[np.ndarray | None] = []
            for s in range(n_octants):
                m_s = kp_slots == s
                if bool(np.any(m_s)):
                    ch_h = np.ascontiguousarray(kp_cslots[m_s], dtype=np.int32)
                    pa_h = np.ascontiguousarray(kp_pslots[m_s], dtype=np.int32)
                    slot_ch_host.append(ch_h)
                    slot_ch_dev.append(_upload_host(queue, ch_h))
                    slot_pa_host.append(pa_h)
                    slot_pa_dev.append(_upload_host(queue, pa_h))
                else:
                    slot_ch_host.append(None)
                    slot_ch_dev.append(None)
                    slot_pa_host.append(None)
                    slot_pa_dev.append(None)
            shared_pa_dev = _dedup_shared_parent_devs(slot_pa_host, slot_pa_dev)
            shared_pa_slice: tuple[int, int] | None = None
            oct_ch_dev: pyopencl.array.Array | None = None
            if shared_pa_dev is not None:
                first_pa_h = next(p for p in slot_pa_host if p is not None)
                shared_pa_slice = _detect_contiguous_slot_slice(first_pa_h)
                if self.dim == 3 and all(c is not None for c in slot_ch_host):
                    stacked_ch = np.ascontiguousarray(
                        np.stack([c for c in slot_ch_host if c is not None], axis=1),
                        dtype=np.int32,
                    )
                    oct_ch_dev = _upload_host(queue, stacked_ch)
            self.octant_levels.append(
                _OctantLevelMap(
                    level=lev,
                    slot_children_dev=tuple(slot_ch_dev),
                    slot_parents_dev=tuple(slot_pa_dev),
                    shared_parents_dev=shared_pa_dev,
                    shared_parents_slice=shared_pa_slice,
                    oct_children_dev=oct_ch_dev,
                )
            )

        leaf_pslots = box_to_proxy_slot[self.leaf_boxes_host]
        stored_mask = leaf_pslots >= 0
        stored_pos = np.flatnonzero(stored_mask).astype(np.int32)
        streamed_pos = np.flatnonzero(~stored_mask).astype(np.int32)

        streamed_pos_by_slot: list[np.ndarray] = [
            np.empty(0, dtype=np.int32) for _ in range(n_octants)
        ]
        streamed_pa_by_slot: list[np.ndarray | None] = [None] * n_octants
        if streamed_pos.size > 0:
            s_bids = self.leaf_boxes_host[streamed_pos]
            s_pids, s_octs = child_parent_host[s_bids], child_octant_host[s_bids]
            s_pa_slots = np.where(
                s_pids >= 0, box_to_proxy_slot[np.maximum(s_pids, 0)], -1
            )
            bad_s = (s_pids < 0) | (s_octs < 0) | (s_pa_slots < 0)
            if bool(np.any(bad_s)):
                bi = int(np.flatnonzero(bad_s)[0])
                raise RuntimeError(
                    f"streamed leaf box {int(s_bids[bi])} has invalid parent "
                    f"{int(s_pids[bi])} / octant {int(s_octs[bi])}"
                )
            for s in range(n_octants):
                m_s = s_octs == s
                if bool(np.any(m_s)):
                    streamed_pos_by_slot[s] = streamed_pos[m_s]
                    streamed_pa_by_slot[s] = np.ascontiguousarray(
                        s_pa_slots[m_s], dtype=np.int32
                    )

        self._n_stored_leaves = int(stored_pos.size)
        if stored_pos.size > 0:
            self._stored_leaf_gather_idx_dev: pyopencl.array.Array | None = (
                self._slice_leaf_gather_dev(queue, stored_pos)
            )
            self._stored_leaf_pos_dev: pyopencl.array.Array | None = (
                _upload_host(queue, np.ascontiguousarray(stored_pos, dtype=np.int32))
                if self._use_fp16_storage
                else None
            )
            self._stored_leaf_proxy_slots_dev: pyopencl.array.Array | None = (
                _upload_host(
                    queue,
                    np.ascontiguousarray(leaf_pslots[stored_pos], dtype=np.int32),
                )
            )
        else:
            self._stored_leaf_gather_idx_dev = None
            self._stored_leaf_pos_dev = None
            self._stored_leaf_proxy_slots_dev = None

        self._streamed_slot_gather_idx_dev: tuple[
            pyopencl.array.Array | None, ...
        ] = tuple(
            self._slice_leaf_gather_dev(queue, p) if p.size > 0 else None
            for p in streamed_pos_by_slot
        )
        self._streamed_slot_leaf_pos_dev: tuple[
            pyopencl.array.Array | None, ...
        ] = tuple(
            _upload_host(queue, np.ascontiguousarray(p, dtype=np.int32))
            if (self._use_fp16_storage and p.size > 0)
            else None
            for p in streamed_pos_by_slot
        )
        streamed_pa_devs: list[pyopencl.array.Array | None] = [
            _upload_host(queue, pa) if pa is not None else None
            for pa in streamed_pa_by_slot
        ]
        self._streamed_shared_parent_slots_dev = _dedup_shared_parent_devs(
            streamed_pa_by_slot, streamed_pa_devs
        )
        self._streamed_slot_parent_slots_dev: tuple[
            pyopencl.array.Array | None, ...
        ] = tuple(streamed_pa_devs)
        self._streamed_shared_parent_slice: tuple[int, int] | None = None
        self._streamed_oct_gidx_dev: pyopencl.array.Array | None = None
        self._streamed_oct_lpos_dev: pyopencl.array.Array | None = None
        if self._streamed_shared_parent_slots_dev is not None:
            first_spa = next(p for p in streamed_pa_by_slot if p is not None)
            self._streamed_shared_parent_slice = _detect_contiguous_slot_slice(
                first_spa
            )
            if (
                self.dim == 3
                and all(p.size > 0 for p in streamed_pos_by_slot)
                and self._leaf_idx_dtype == np.dtype(np.int32)
            ):
                n_sl_s = int(first_spa.size)
                if n_sl_s * 8 * self.n_q * 4 <= (256 << 20):
                    oct_pos_flat = np.ascontiguousarray(
                        np.stack(streamed_pos_by_slot, axis=1).ravel(),
                        dtype=np.int32,
                    )
                    self._streamed_oct_gidx_dev = self._slice_leaf_gather_dev(
                        queue, oct_pos_flat
                    ).reshape(n_sl_s, 8, self.n_q)
                    if self._use_fp16_storage:
                        stacked_lpos = np.ascontiguousarray(
                            np.stack(streamed_pos_by_slot, axis=1), dtype=np.int32
                        )
                        self._streamed_oct_lpos_dev = _upload_host(
                            queue, stacked_lpos
                        )

    def _init_proxy_shards(self, queue: cl.CommandQueue | None) -> None:
        """Allocate persistent sharded proxy_q / proxy_u buffers (and FP16 scales if
        active).
        """
        self._proxy_shard_plan_cache: dict[
            tuple[int, int, int],
            list[tuple[int, pyopencl.array.Array, pyopencl.array.Array]],
        ] = {}
        self._batch_proxy_cache: (
            tuple[
                int,
                tuple[pyopencl.array.Array, ...],
                tuple[pyopencl.array.Array, ...],
                tuple[pyopencl.array.Array, ...] | None,
                tuple[pyopencl.array.Array, ...] | None,
            ]
            | None
        ) = None
        self._batch_slab_cache: dict[tuple[int, int], tuple[_PWSlabPlan, ...]] = {}
        if queue is None:
            self._proxy_shard_size = max(1, self.n_proxy_boxes)
            self._proxy_q_shards: tuple[Any, ...] = ()
            self._proxy_u_shards: tuple[Any, ...] = ()
            self._proxy_q_scales: tuple[Any, ...] | None = None
            self._proxy_u_scales: tuple[Any, ...] | None = None
            self._proxy_q_dev: Any = None
            self._proxy_u_dev: Any = None
            return
        _, cla = _require_pyopencl()
        proxy_shape = (self.n_proxy,) * self.dim
        storage_dt = (
            np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        )
        bytes_per_proxy = (
            max(self.n_in, self.n_out)
            * (self.n_proxy**self.dim)
            * storage_dt.itemsize
        )
        max_alloc = int(getattr(queue.device, "max_mem_alloc_size", 0))
        shard_budget = int(0.75 * max_alloc) if max_alloc > 0 else 0
        if shard_budget > 0 and self.n_proxy_boxes * bytes_per_proxy > shard_budget:
            self._proxy_shard_size = max(1, shard_budget // max(1, bytes_per_proxy))
        else:
            self._proxy_shard_size = max(1, self.n_proxy_boxes)

        counts = (
            [0]
            if self.n_proxy_boxes == 0
            else [
                min(self.n_proxy_boxes, s0 + self._proxy_shard_size) - s0
                for s0 in range(0, self.n_proxy_boxes, self._proxy_shard_size)
            ]
        )
        self._proxy_q_shards = tuple(
            cla.empty(
                queue,
                (cnt, self.n_in, *proxy_shape),
                dtype=storage_dt,
                allocator=self._mem_pool,
            )
            for cnt in counts
        )
        self._proxy_u_shards = tuple(
            cla.empty(
                queue,
                (cnt, self.n_out, *proxy_shape),
                dtype=storage_dt,
                allocator=self._mem_pool,
            )
            for cnt in counts
        )
        if self._use_fp16_storage:
            self._proxy_q_scales: tuple[pyopencl.array.Array, ...] | None = tuple(
                cla.empty(
                    queue,
                    (cnt, self.n_in),
                    dtype=np.float32,
                    allocator=self._mem_pool,
                )
                for cnt in counts
            )
            self._proxy_u_scales: tuple[pyopencl.array.Array, ...] | None = tuple(
                cla.empty(
                    queue,
                    (cnt, self.n_out),
                    dtype=np.float32,
                    allocator=self._mem_pool,
                )
                for cnt in counts
            )
        else:
            self._proxy_q_scales = None
            self._proxy_u_scales = None
        self._proxy_q_dev = self._proxy_q_shards[0]
        self._proxy_u_dev = self._proxy_u_shards[0]
