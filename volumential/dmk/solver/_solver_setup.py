# SPDX-License-Identifier: MIT
"""Initialization, host/device maps, and proxy-shard storage for DMKBoxTreeSolver."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import _WeakCacheDict, to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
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


class _DMKSolverSetupBase:
    """Setup, cached topology maps, and proxy-shard storage for DMKBoxTreeSolver."""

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
        periodic: bool = False,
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
        self._is_native_c = self.backend == "loopty-c"
        if self._is_native_c and not native_c_available():
            raise NativeCUnavailableError(
                "DMKBoxTreeSolver(backend='loopty-c') requires a C99 compiler."
            )
        if not self._is_native_c:
            cl_mod, cla_mod = _require_pyopencl()
            cl_tools = _require_pyopencl_tools()
            if queue is None:
                raise ValueError(
                    "DMKBoxTreeSolver(backend='opencl') requires an OpenCL queue."
                )
        else:
            cl_mod = cla_mod = cl_tools = None

        self.queue: Any = queue
        self._exec_queue: Any = None if self._is_native_c else queue
        self.tree, self.trav, self.kernel, self.plan = tree, trav, kernel, plan
        self.transform, self.local_evaluator = transform, local_evaluator
        self.exclude_self = bool(exclude_self)
        self.volume_projection = bool(volume_projection)
        plan_periodic = bool(getattr(plan, "periodic", False))
        if periodic and not plan_periodic:
            raise ValueError(
                "periodic=True requires a periodic DMKPlanSpec "
                "(select_dmk_parameters(..., periodic=True))."
            )
        self.periodic = bool(periodic or plan_periodic)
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

        if max_workspace_bytes is not None and int(max_workspace_bytes) < 1:
            raise ValueError(
                f"max_workspace_bytes must be >= 1, got {max_workspace_bytes!r}"
            )
        self.max_workspace_bytes = (
            _default_workspace_bytes(self._exec_queue)
            if max_workspace_bytes is None
            else int(max_workspace_bytes)
        )
        if self._exec_queue is not None:
            assert cl_mod is not None and cl_tools is not None
            ooo = cl_mod.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE
            if bool(getattr(self._exec_queue, "properties", 0) & ooo):
                raise ValueError(
                    "DMKBoxTreeSolver requires an in-order OpenCL queue"
                )
            imm = cl_tools.ImmediateAllocator(self._exec_queue)
            self._mem_pool: Any = cl_tools.MemoryPool(imm)
            self._host_scratch: HostScratchPool | None = None
        else:
            self._mem_pool, self._host_scratch = None, HostScratchPool()

        self.dim = int(kernel.dim)
        self.n_in, self.n_out = int(kernel.n_in), int(kernel.n_out)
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
            if self._exec_queue is None
            else cla_mod.to_device(self._exec_queue, np.zeros(1, dtype=np.int32))
        )

        self.root_extent = float(tree.root_extent)
        box_levels = to_host(queue, tree.box_levels).astype(np.int32)
        n_boxes = int(box_levels.size)
        box_centers = to_host(queue, tree.box_centers)[:, :n_boxes].astype(float)
        box_cids = to_host(queue, tree.box_child_ids)[:, :n_boxes].astype(np.int32)
        box_sstarts = to_host(queue, tree.box_source_starts).astype(np.int64)
        box_scounts = to_host(queue, tree.box_source_counts_nonchild).astype(
            np.int32
        )
        if box_centers.shape[0] != self.dim:
            raise ValueError(
                f"tree dimension {box_centers.shape[0]} != kernel.dim {self.dim}"
            )

        self.n_boxes = n_boxes
        self.max_level = int(np.max(box_levels)) if n_boxes > 0 else 0
        self.box_levels_host, self.box_centers_host = box_levels, box_centers
        self.is_leaf_host = np.all(box_cids == 0, axis=0)
        self.leaf_boxes_host = np.flatnonzero(self.is_leaf_host).astype(np.int32)
        self.n_leaves = int(self.leaf_boxes_host.size)
        self._tree_sources_host_cache: np.ndarray | None = None
        self._user_source_ids_host_cache: np.ndarray | None = None
        self._sorted_target_ids_host_cache: np.ndarray | None = None
        self.n_pts = int(getattr(tree, "nsources", len(tree.sources[0])))

        if q_order is None:
            if self.n_leaves == 0:
                raise ValueError("tree has no leaf boxes")
            n_q0 = int(box_scounts[self.leaf_boxes_host[0]])
            q_order = round(n_q0 ** (1.0 / self.dim))
            if q_order**self.dim != n_q0:
                raise ValueError(
                    f"leaf point count {n_q0} is not a {self.dim}D tensor power"
                )
        self.q_order, self.n_q = int(q_order), int(q_order) ** self.dim
        self._leaf_idx_dtype = np.dtype(
            np.int32 if self.n_pts < (1 << 31) else np.int64
        )

        exec_q = self._exec_queue
        q_nodes_1d, q_weights_1d = _cached_q_quad_1d(self.q_order)
        self._leaf_gather_idx_host_cache: np.ndarray | None = None
        self._leaf_gather_idx_dev_cache: Any | None = None
        self._uniform_leaf_meta = _try_build_leaf_gather_indices_device(
            exec_q, tree, self.leaf_boxes_host, box_centers, box_levels,
            box_sstarts, box_scounts, self.root_extent, q_nodes_1d,
            n_pts=self.n_pts, idx_dtype=self._leaf_idx_dtype,
            transform=self.transform,
        )
        if self._uniform_leaf_meta is None:
            self._leaf_gather_idx_host_cache = _build_leaf_gather_indices(
                self.tree_sources_host, self.leaf_boxes_host, box_centers,
                box_levels, box_sstarts, box_scounts, self.root_extent, q_nodes_1d,
            )
        self._user_source_ids_dev_cache: Any | None = None
        self._sorted_target_ids_dev_cache: Any | None = None
        self.leaf_boxes_dev = _upload_host(exec_q, self.leaf_boxes_host)

        self.sigma_levels: list[float] = [
            _resolve_plan_sigma(plan, lev, self.root_extent * (0.5**lev))
            for lev in range(self.max_level + 1)
        ]
        self.n_proxy = int(
            self._select_n_proxy(kernel, plan) if n_proxy is None else n_proxy
        )
        self.proxy_basis = "chebyshev"
        self.proxy_nodes_host = _proxy_nodes_1d(self.n_proxy, self.proxy_basis)

        self._init_1d_transfer_mats(exec_q, q_weights_1d, box_levels)
        self.root_pw_plan = self._build_root_pw_plan(exec_q, self.proxy_nodes_host)
        raw_diff_plans = [
            self._build_diff_pw_plan(exec_q, lev, self.proxy_nodes_host)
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
        b2p = np.full(self.n_boxes, -1, dtype=np.int32)
        b2p[self.proxy_boxes_host] = np.arange(self.n_proxy_boxes, dtype=np.int32)
        self.box_to_proxy_slot_host = b2p

        self._init_octant_and_leaf_maps(
            exec_q, box_levels, box_centers, box_cids, b2p
        )
        self._init_proxy_shards(exec_q)

        if self._user_max_workspace_bytes is None and exec_q is not None:
            assert cl_mod is not None
            dev = getattr(exec_q, "device", None)
            is_gpu = dev is not None and bool(dev.type & cl_mod.device_type.GPU)
            gmem = int(getattr(dev, "global_mem_size", 0)) if is_gpu else 0
            if gmem > 0:
                headroom = int(0.85 * gmem) - self._estimate_persistent_device_bytes(
                    raw_diff_plans
                )
                if headroom < self.max_workspace_bytes:
                    self.max_workspace_bytes = max(
                        1 << 20, int(0.8 * max(0, headroom))
                    )

        self.diff_pw_plans: list[Any] = [
            self._finalize_pw_plan(exec_q, lp_plan, b2p)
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
                self.leaf_boxes_host, box_centers, box_levels,
                self.root_extent, trav, queue=queue, periodic=self.periodic,
            )
        )

    def _select_n_proxy(self, kernel: DMKKernelProtocol, plan: DMKPlanSpec) -> int:
        """Select minimal Chebyshev proxy order satisfying *plan*'s tolerance."""
        import scipy.special as sp

        from volumential.dmk.kernels import DMKKernel

        use_env = isinstance(kernel, DMKKernel)
        profiles: list[tuple[np.ndarray, np.ndarray]] = []

        def _add_prof(
            b_ext: float, k1: np.ndarray, fn: Callable[[tuple[np.ndarray, ...]], Any]
        ) -> None:
            kp = np.abs(k1[k1 >= 0.0])
            if use_env:
                kg = tuple(
                    kp if a == 0 else np.zeros_like(kp) for a in range(self.dim)
                )
                norm = _normalize_kernel_eval(
                    fn(kg), self.n_out, self.n_in, (kp.size,)
                )
                s_e = np.max(np.abs(norm), axis=(0, 1))
                env = s_e / max(float(np.max(s_e)) if s_e.size else 1.0, 1e-300)
            else:
                env = np.ones_like(kp)
            profiles.append((0.5 * b_ext * kp, env))

        b0 = float(self.root_extent)
        k1_r, _, win_r = _resolve_plan_pw_grid(plan, self.dim, 0, b0, is_root=True)
        root_fn = (
            (lambda kg: kernel.eval_periodic_root_fourier(kg, self.sigma_levels[0]))  # type: ignore[attr-defined]
            if self.periodic
            else (
                lambda kg: kernel.eval_root_fourier(
                    kg, self.sigma_levels[0], win_r
                )
            )
        )
        _add_prof(b0, k1_r, root_fn)
        for lev in range(min(self.max_level, len(plan.diff_levels))):
            b_l = self.root_extent * (0.5**lev)
            k1_l, _, _ = _resolve_plan_pw_grid(
                plan, self.dim, lev, b_l, is_root=False
            )
            sf_l, sc_l = self.sigma_levels[lev + 1], self.sigma_levels[lev]
            _add_prof(
                b_l, k1_l,
                lambda kg, _sf=sf_l, _sc=sc_l: kernel.eval_diff_fourier(
                    kg, _sf, _sc
                ),
            )

        lo, ptol = max(self.q_order, 4), float(plan.eps) / (20.0 * self.dim)
        nonempty = [(om, env) for om, env in profiles if om.size > 0]
        if not nonempty:
            return lo

        def _ok(pv: int) -> bool:
            return all(
                float(np.max(2.0 * np.abs(sp.jv(pv, om)) * env)) <= ptol
                for om, env in nonempty
            )

        if _ok(lo):
            return lo
        hi = lo
        while hi < 512 and not _ok(hi):
            lo, hi = hi, min(512, hi * 2)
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
        q_w1d: np.ndarray,
        box_levels: np.ndarray,
    ) -> None:
        """Upload cached 1D P2Proxy/Proxy2P/Refine/Coarsen/L2P/P2L & GL weights."""
        dt = self.real_dtype

        def _build_mats() -> tuple[Any, ...]:
            m_p2p, m_p2q, m_ref, m_coa, m_l2p, m_p2l = _cached_1d_transfer_mats(
                self.q_order, self.n_proxy, self.proxy_basis, self.volume_projection
            )

            def _up(m: np.ndarray) -> Any:
                return _upload_2d_with_t_cache(queue, np.ascontiguousarray(m, dt))

            return (
                _up(m_p2p), _up(m_p2q),
                tuple(_up(m) for m in m_ref), tuple(_up(m) for m in m_coa),
                tuple(_up(m) for m in m_l2p), tuple(_up(m) for m in m_p2l),
                _up(np.vstack(m_ref)), _up(np.hstack(m_coa)),
                _up(np.hstack(m_l2p)), _up(np.vstack(m_p2l)),
            )

        if queue is None:
            (
                m_p2p_d, m_p2q_d, m_ref, m_coa, m_l2p, m_p2l,
                self._m_ref_stack_dev, self._m_coa_stack_dev,
                self._m_l2p_stack_dev, self._m_p2l_stack_dev,
            ) = _build_mats()
            self._m_ref_stack_t: Any = np.ascontiguousarray(self._m_ref_stack_dev.T)
            self._m_coa_stack_t: Any = np.ascontiguousarray(self._m_coa_stack_dev.T)
            self._m_l2p_stack_t: Any = np.ascontiguousarray(self._m_l2p_stack_dev.T)
            self._m_p2l_stack_t: Any = np.ascontiguousarray(self._m_p2l_stack_dev.T)
        else:
            bucket = _ctx_dev_bucket(queue)
            t_key = (
                "transfer_1d", self.q_order, self.n_proxy,
                self.proxy_basis, self.volume_projection, dt.str,
            )
            c = bucket.get(t_key)
            if c is None:
                c = _build_mats()
                bucket[t_key] = c
            m_p2p_d, m_p2q_d = c[0].with_queue(queue), c[1].with_queue(queue)
            m_ref, m_coa, m_l2p, m_p2l = (
                [m.with_queue(queue) for m in grp] for grp in c[2:6]
            )
            (
                self._m_ref_stack_dev, self._m_coa_stack_dev,
                self._m_l2p_stack_dev, self._m_p2l_stack_dev,
            ) = (m.with_queue(queue) for m in c[6:10])
            self._m_ref_stack_t = self._m_coa_stack_t = None
            self._m_l2p_stack_t = self._m_p2l_stack_t = None

        self.p2proxy_mats_dev = tuple([m_p2p_d] * self.dim)
        self.proxy2p_mats_dev = tuple([m_p2q_d] * self.dim)
        n_oct = 1 << self.dim
        self.parent2child_mats_dev = tuple(
            tuple(m_ref[(s >> ax) & 1] for ax in range(self.dim))
            for s in range(n_oct)
        )
        self.proxy2parent_mats_dev = tuple(
            tuple(m_coa[(s >> ax) & 1] for ax in range(self.dim))
            for s in range(n_oct)
        )
        self.leaf2parent_mats_dev = tuple(
            tuple(m_l2p[(s >> ax) & 1] for ax in range(self.dim))
            for s in range(n_oct)
        )
        self.parent2leaf_mats_dev = tuple(
            tuple(m_p2l[(s >> ax) & 1] for ax in range(self.dim))
            for s in range(n_oct)
        )

        self._default_gl_weights_tree_dev: Any | None = None
        if self.volume_projection:
            w_nd = q_w1d
            for _ in range(self.dim - 1):
                w_nd = np.multiply.outer(w_nd, q_w1d)
            w_flat = w_nd.ravel()
            h_l = 0.5 * self.root_extent * np.exp2(
                -box_levels[self.leaf_boxes_host].astype(np.float64)
            )
            l_sc = h_l**self.dim
            if self._uniform_leaf_meta is not None:
                _, inv_p0, l_blks, _ = self._uniform_leaf_meta
                dfs_sc = np.empty(self.n_leaves, dtype=dt)
                dfs_sc[l_blks] = l_sc.astype(dt, copy=False)
                w_raw = np.ascontiguousarray(w_flat[inv_p0], dtype=dt)
                if queue is None or self.n_leaves < _SMALL_TREE_LEAF_THRESHOLD:
                    flat = (dfs_sc[:, None] * w_raw[None, :]).ravel()
                    self._default_gl_weights_tree_dev = _upload_host(
                        queue, np.ascontiguousarray(flat, dtype=dt)
                    )
                else:
                    self._default_gl_weights_tree_dev, _ = (
                        dmk_fill_contiguous_leaf_weights(
                            queue, _upload_host(queue, dfs_sc),
                            _upload_host(queue, w_raw), transform=self.transform,
                        )
                    )
            else:
                w_tree = np.zeros(self.n_pts, dtype=dt)
                w_tree[self.leaf_gather_idx_host] = (
                    l_sc[:, None] * w_flat[None, :]
                ).astype(dt)
                self._default_gl_weights_tree_dev = _upload_host(queue, w_tree)

    def _slice_leaf_gather_dev(
        self, queue: cl.CommandQueue | None, pos_arr: np.ndarray
    ) -> Any:
        """Build host/device ``(len(pos_arr), n_q)`` leaf gather indices."""
        if self._uniform_leaf_meta is not None:
            perm0, _, _, begs = self._uniform_leaf_meta
            begs_sub = begs[pos_arr]
            if queue is None or pos_arr.size < _SMALL_TREE_LEAF_THRESHOLD:
                arr = np.ascontiguousarray(
                    begs_sub[:, None] + perm0[None, :], dtype=self._leaf_idx_dtype
                )
                return _upload_host(queue, arr)
            b_d = _upload_host(
                queue, np.ascontiguousarray(begs_sub, dtype=self._leaf_idx_dtype)
            )
            p_d = _upload_host(
                queue, np.ascontiguousarray(perm0, dtype=self._leaf_idx_dtype)
            )
            return dmk_fill_uniform_leaf_gather(
                queue, b_d, p_d, idx_dtype=self._leaf_idx_dtype,
                transform=self.transform,
            )[0]
        arr = np.ascontiguousarray(
            self.leaf_gather_idx_host[pos_arr], dtype=self._leaf_idx_dtype
        )
        return _upload_host(queue, arr)

    def _init_octant_and_leaf_maps(
        self,
        queue: cl.CommandQueue | None,
        box_levels: np.ndarray,
        box_centers: np.ndarray,
        box_cids: np.ndarray,
        b2p: np.ndarray,
    ) -> None:
        """Build per-level octant maps and stored/streamed leaf partitions."""
        n_oct = 1 << self.dim
        ch_pa = np.full(self.n_boxes, -1, dtype=np.int32)
        ch_oct = np.full(self.n_boxes, -1, dtype=np.int32)
        self.octant_levels: list[Any] = []

        for lev in range(1, self.max_level + 1):
            pas = np.flatnonzero(
                (box_levels == lev - 1) & (~self.is_leaf_host)
            ).astype(np.int32, copy=False)
            if pas.size == 0:
                continue
            cids = box_cids[:, pas]
            valid = cids != 0
            if not bool(np.any(valid)):
                continue
            vc = cids[valid]
            vp = np.broadcast_to(pas[None, :], cids.shape)[valid]
            vs = np.zeros(vc.size, dtype=np.int32)
            for ax in range(self.dim):
                bit = (box_centers[ax, vc] > box_centers[ax, vp]).astype(np.int32)
                vs |= bit << ax
            ch_pa[vc], ch_oct[vc] = vp, vs
            vcs = b2p[vc]
            keep = vcs >= 0
            if not bool(np.any(keep)):
                continue
            ks, kc, kp = vs[keep], vcs[keep], b2p[vp[keep]]
            sch = [
                np.ascontiguousarray(kc[ks == s], np.int32)
                if np.any(ks == s) else None
                for s in range(n_oct)
            ]
            spa = [
                np.ascontiguousarray(kp[ks == s], np.int32)
                if np.any(ks == s) else None
                for s in range(n_oct)
            ]
            sch_d = [_upload_host(queue, c) if c is not None else None for c in sch]
            spa_d = [_upload_host(queue, p) if p is not None else None for p in spa]
            sh_pa = _dedup_shared_parent_devs(spa, spa_d)
            sh_sl = oct_cd = None
            if sh_pa is not None:
                sh_sl = _detect_contiguous_slot_slice(
                    next(p for p in spa if p is not None)
                )
                if self.dim == 3 and all(c is not None for c in sch):
                    stk = np.stack([c for c in sch if c is not None], axis=1)
                    oct_cd = _upload_host(queue, np.ascontiguousarray(stk, np.int32))
            self.octant_levels.append(
                _OctantLevelMap(
                    lev, tuple(sch_d), tuple(spa_d), sh_pa, sh_sl, oct_cd
                )
            )

        l_pslots = b2p[self.leaf_boxes_host]
        st_pos = np.flatnonzero(l_pslots >= 0).astype(np.int32)
        sr_pos = np.flatnonzero(l_pslots < 0).astype(np.int32)
        sr_by_s: list[np.ndarray] = [
            np.empty(0, dtype=np.int32) for _ in range(n_oct)
        ]
        sr_pa_s: list[np.ndarray | None] = [None] * n_oct
        if sr_pos.size > 0:
            sb = self.leaf_boxes_host[sr_pos]
            sp, so = ch_pa[sb], ch_oct[sb]
            sp_sl = np.where(sp >= 0, b2p[np.maximum(sp, 0)], -1)
            if bool(np.any((sp < 0) | (so < 0) | (sp_sl < 0))):
                raise RuntimeError("streamed leaf box has invalid parent/octant")
            for s in range(n_oct):
                ms = so == s
                if bool(np.any(ms)):
                    sr_by_s[s] = sr_pos[ms]
                    sr_pa_s[s] = np.ascontiguousarray(sp_sl[ms], dtype=np.int32)

        self._n_stored_leaves = int(st_pos.size)
        self._stored_leaf_gather_idx_dev: Any | None = (
            self._slice_leaf_gather_dev(queue, st_pos) if st_pos.size else None
        )
        self._stored_leaf_pos_dev: Any | None = (
            _upload_host(queue, np.ascontiguousarray(st_pos, dtype=np.int32))
            if (st_pos.size and self._use_fp16_storage)
            else None
        )
        self._stored_leaf_proxy_slots_dev: Any | None = (
            _upload_host(queue, np.ascontiguousarray(l_pslots[st_pos], np.int32))
            if st_pos.size
            else None
        )
        self._streamed_slot_gather_idx_dev: tuple[Any | None, ...] = tuple(
            self._slice_leaf_gather_dev(queue, p) if p.size else None
            for p in sr_by_s
        )
        self._streamed_slot_leaf_pos_dev: tuple[Any | None, ...] = tuple(
            _upload_host(queue, np.ascontiguousarray(p, dtype=np.int32))
            if (self._use_fp16_storage and p.size)
            else None
            for p in sr_by_s
        )
        sr_pa_d: list[Any | None] = [
            _upload_host(queue, p) if p is not None else None for p in sr_pa_s
        ]
        self._streamed_shared_parent_slots_dev = _dedup_shared_parent_devs(
            sr_pa_s, sr_pa_d
        )
        self._streamed_slot_parent_slots_dev: tuple[Any | None, ...] = tuple(sr_pa_d)
        self._streamed_shared_parent_slice: tuple[int, int] | None = None
        self._streamed_oct_gidx_dev: Any | None = None
        self._streamed_oct_lpos_dev: Any | None = None
        if self._streamed_shared_parent_slots_dev is not None:
            f_spa = next(p for p in sr_pa_s if p is not None)
            self._streamed_shared_parent_slice = _detect_contiguous_slot_slice(f_spa)
            can_oct = (
                self.dim == 3 and all(p.size > 0 for p in sr_by_s)
                and self._leaf_idx_dtype == np.dtype(np.int32)
                and int(f_spa.size) * 8 * self.n_q * 4 <= (256 << 20)
            )
            if can_oct:
                oct_p = np.ascontiguousarray(np.stack(sr_by_s, axis=1), np.int32)
                self._streamed_oct_gidx_dev = self._slice_leaf_gather_dev(
                    queue, oct_p.ravel()
                ).reshape(int(f_spa.size), 8, self.n_q)
                if self._use_fp16_storage:
                    self._streamed_oct_lpos_dev = _upload_host(queue, oct_p)

    def _init_proxy_shards(self, queue: cl.CommandQueue | None) -> None:
        """Allocate persistent sharded proxy_q / proxy_u buffers."""
        self._proxy_shard_plan_cache: _WeakCacheDict = _WeakCacheDict()
        self._batch_proxy_cache: Any | None = None
        self._batch_slab_cache: dict[tuple[int, int], tuple[_PWSlabPlan, ...]] = {}
        psh = (self.n_proxy,) * self.dim
        sdt = np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        if queue is None:
            self._proxy_shard_size = max(1, self.n_proxy_boxes)
            counts = [self.n_proxy_boxes]

            def _alloc(sh: tuple[int, ...], dt: Any) -> Any:
                return np.zeros(sh, dtype=dt)
        else:
            _, cla = _require_pyopencl()
            b_per = (
                max(self.n_in, self.n_out) * (self.n_proxy**self.dim) * sdt.itemsize
            )
            sb = int(0.75 * int(getattr(queue.device, "max_mem_alloc_size", 0)))
            self._proxy_shard_size = (
                max(1, sb // max(1, b_per))
                if (sb > 0 and self.n_proxy_boxes * b_per > sb)
                else max(1, self.n_proxy_boxes)
            )
            counts = (
                [0]
                if self.n_proxy_boxes == 0
                else [
                    min(self.n_proxy_boxes, s0 + self._proxy_shard_size) - s0
                    for s0 in range(0, self.n_proxy_boxes, self._proxy_shard_size)
                ]
            )

            def _alloc(sh: tuple[int, ...], dt: Any) -> Any:
                return cla.empty(queue, sh, dtype=dt, allocator=self._mem_pool)

        self._proxy_q_shards: tuple[Any, ...] = tuple(
            _alloc((c, self.n_in, *psh), sdt) for c in counts
        )
        self._proxy_u_shards: tuple[Any, ...] = tuple(
            _alloc((c, self.n_out, *psh), sdt) for c in counts
        )
        self._proxy_q_scales: tuple[Any, ...] | None = (
            tuple(_alloc((c, self.n_in), np.float32) for c in counts)
            if self._use_fp16_storage
            else None
        )
        self._proxy_u_scales: tuple[Any, ...] | None = (
            tuple(_alloc((c, self.n_out), np.float32) for c in counts)
            if self._use_fp16_storage
            else None
        )
        self._proxy_q_dev = self._proxy_q_shards[0]
        self._proxy_u_dev = self._proxy_u_shards[0]
