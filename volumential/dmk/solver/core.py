# SPDX-License-Identifier: MIT
"""Public DMKBoxTreeSolver evaluation, gradient, batching, and precision trace."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import (
    attach_event,
    ensure_contiguous_device,
    to_host,
)
from volumential._runtime.native_c_backend import gather_channels_1d_native_c
from volumential._runtime.precision import (
    PrecisionReport,
    PrecisionStageError,
    PrecisionTrace,
    compute_stage_rel_l2,
    resolve_precision,
)
from volumential.dmk.solver._device_cache import _is_cl_array, _require_pyopencl
from volumential.dmk.solver._solver_stages import _DMKSolverStagesBase


if TYPE_CHECKING:
    import pyopencl.array


class DMKBoxTreeSolver(_DMKSolverStagesBase):
    """Unified OpenCL / Loopty Native-C multilevel DMK solver on a boxtree."""

    def _resolve_out_ret_dtype(
        self, in_dt_orig: np.dtype, eff_rw: bool
    ) -> np.dtype:
        """Resolve public output dtype from input dtype and precision settings."""
        if self.precision_mode == "fp64" or eff_rw:
            return self.proxy_dtype
        narrow = (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.complex64))
        if in_dt_orig in narrow:
            return np.dtype(np.complex64 if self.is_complex else np.float32)
        return np.dtype(np.complex128 if self.is_complex else np.float64)

    def _maybe_to_device(self, arr: np.ndarray, return_device: bool) -> Any:
        """Upload *arr* to ``self.queue`` if *return_device* is ``True``."""
        if not return_device:
            return arr
        if self.queue is None:
            _require_pyopencl()
            raise ValueError("return_device=True requires an OpenCL command queue.")
        return _require_pyopencl()[1].to_device(
            self.queue, np.ascontiguousarray(arr)
        )

    def _maybe_dynamic_range_fallback(
        self, q_in: Any, *, record_trace: bool
    ) -> Any | None:
        """Check host dynamic range in narrow precision modes and return fallback."""
        if _is_cl_array(q_in) or self.precision_mode not in (
            "fp16", "fp32", "mixed"
        ):
            return None
        dr = self.precision_policy.check_dynamic_range(q_in, per_box=True)
        self._last_safety_margin = dr.safety_margin
        if not self.precision_policy.allow_fallback:
            return None
        need_64 = (not dr.fp32_safe) and dr.reason != "nonfinite_values"
        need_32 = self.precision_mode == "fp16" and not dr.fp16_safe and dr.fp32_safe
        if not (need_64 or need_32):
            return None
        fb_mode = "fp64" if need_64 else "fp32"
        fb = (
            self._get_fp64_trace_ref_solver()
            if need_64 else self._get_fp32_fallback_solver()
        )
        if record_trace:
            fb_r = resolve_precision(
                fb_mode, eps=self.precision_report.eps, has_fp16=False,
                is_complex=self.is_complex, policy=self.precision_policy,
            )
            self.last_precision_trace = PrecisionTrace(
                report=PrecisionReport(
                    requested=self.precision_report.requested,
                    resolved=fb_r.resolved,
                    work_real_dtype=fb_r.work_real_dtype,
                    work_complex_dtype=fb_r.work_complex_dtype,
                    storage_dtype=fb_r.storage_dtype,
                    vram_ratio_vs_fp64=fb_r.vram_ratio_vs_fp64,
                    stage_dtypes=fb_r.stage_dtypes,
                    eps=self.precision_report.eps,
                    source="fallback_dynamic_range",
                    dynamic_range_safety_margin=dr.safety_margin,
                    fallback_reason=dr.reason,
                ),
                table_bytes=fb.proxy_memory_bytes,
                fp64_table_bytes=self.fp64_proxy_memory_bytes,
                dynamic_range_safety_margin=dr.safety_margin,
                fallback_reason=dr.reason,
            )
        return fb

    def _coerce_weights(
        self, q_weights: Any | None, *, in_tree_order: bool, tf: str, alloc: Any
    ) -> tuple[Any | None, Any | None]:
        """Coerce optional *q_weights* (or return default GL weights)."""
        if q_weights is None:
            return (
                (self._default_gl_weights_tree_dev, None)
                if self.volume_projection else (None, None)
            )
        loc_dt = np.dtype(np.float64) if self.precision_mode == "mixed" else None
        return self._coerce_to_tree_dev(
            q_weights, in_tree_order=in_tree_order, expected_shape=(self.n_pts,),
            target_dtype=self.real_dtype, local_dtype=loc_dt,
            tf=tf, alloc=alloc, name="q_weights", flatten_1d=True,
        )

    def _finalize_tree_output(
        self, arr_tree: Any, *, in_tree_order: bool, is_1d_input: bool,
        out_ret_dtype: np.dtype, return_device: bool, tf: str, evt: Any,
    ) -> Any:
        """Reorder tree output to user order, cast, and optionally upload."""
        if not self._is_native_c and not isinstance(arr_tree, np.ndarray):
            attach_event(arr_tree, evt)
            q = self._exec_queue
            if return_device:
                if in_tree_order:
                    oc = (
                        arr_tree if np.dtype(arr_tree.dtype) == out_ret_dtype
                        else arr_tree.with_queue(q).astype(out_ret_dtype, queue=q)
                    )
                    out_r = (
                        oc.reshape(self.n_pts)
                        if (is_1d_input and self.n_out == 1) else oc
                    )
                    attach_event(out_r, evt)
                    return out_r
                if self.n_pts < (1 << 31):
                    wlist = [evt] if evt is not None else None
                    ou, pev = self._permute_channels_device(
                        arr_tree, self._get_sorted_target_ids_dev(),
                        out_dtype=out_ret_dtype, transform=tf, wait_for=wlist,
                    )
                    out_r = (
                        ou.reshape(self.n_pts)
                        if (is_1d_input and self.n_out == 1) else ou
                    )
                    attach_event(out_r, pev)
                    return out_r
            arr_h = arr_tree.get(queue=q)
        else:
            arr_h = np.asarray(arr_tree)

        if in_tree_order:
            pot = arr_h
        elif self._is_native_c:
            sids = self.sorted_target_ids_host.astype(
                self._leaf_idx_dtype, copy=False
            )
            pot = gather_channels_1d_native_c(np.ascontiguousarray(arr_h), sids)
        else:
            pot = arr_h[:, self.sorted_target_ids_host]
        if np.dtype(pot.dtype) != out_ret_dtype:
            pot = pot.astype(out_ret_dtype, copy=False)
        if is_1d_input and self.n_out == 1:
            pot = pot.reshape(self.n_pts)
        return self._maybe_to_device(pot, return_device)

    def evaluate(
        self,
        charges: pyopencl.array.Array | np.ndarray,
        *,
        q_weights: pyopencl.array.Array | np.ndarray | None = None,
        in_tree_order: bool = False,
        include_local: bool = True,
        return_grad: bool = False,
        transform: str | None = None,
        return_device: bool = False,
        return_work_dtype: bool | None = None,
        trace_precision: bool | None = None,
        _stage_snapshots: dict[str, np.ndarray] | None = None,
    ) -> Any:
        """Evaluate the DMK potential (or ``(pot, grad)``) for *charges*."""
        tf = self.transform if transform is None else transform
        alloc = self._mem_pool
        eff_rw = (
            self.return_work_dtype
            if return_work_dtype is None else bool(return_work_dtype)
        )
        act_tr = (
            self.trace_precision
            if trace_precision is None else bool(trace_precision)
        ) and _stage_snapshots is None
        snaps: dict[str, np.ndarray] | None = (
            _stage_snapshots
            if _stage_snapshots is not None else ({} if act_tr else None)
        )

        q_in: Any = charges if _is_cl_array(charges) else np.asarray(charges)
        in_dt_orig, is_1d = np.dtype(q_in.dtype), q_in.ndim == 1
        if is_1d:
            if self.n_in != 1:
                raise ValueError(f"1D charges require n_in=1, got n_in={self.n_in}")
            q_in = q_in.reshape(1, self.n_pts)

        if _stage_snapshots is None:
            fb = self._maybe_dynamic_range_fallback(q_in, record_trace=True)
            if fb is not None:
                return fb.evaluate(
                    charges, q_weights=q_weights, in_tree_order=in_tree_order,
                    include_local=include_local, return_grad=return_grad,
                    transform=tf, return_device=return_device,
                    return_work_dtype=eff_rw, trace_precision=False,
                )

        out_dt = self._resolve_out_ret_dtype(in_dt_orig, eff_rw)
        t_dt = self.complex_dtype if self.is_complex else self.real_dtype
        l_dt = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed" else None
        )
        ch_t, ch_loc = self._coerce_to_tree_dev(
            q_in, in_tree_order=in_tree_order,
            expected_shape=(self.n_in, self.n_pts),
            target_dtype=t_dt, local_dtype=l_dt, tf=tf, alloc=alloc, name="charges",
        )
        w_t, w_loc = self._coerce_weights(
            q_weights, in_tree_order=in_tree_order, tf=tf, alloc=alloc
        )

        b_lf = (
            2 * max(self.n_in, self.n_out)
            * (max(self.q_order, self.n_proxy) ** self.dim)
            * self.proxy_dtype.itemsize
        )
        l_chk = max(1, self.max_workspace_bytes // max(1, b_lf))
        evt, lf_f16, _ = self._run_stage1_p2proxy(
            ch_t, w_t, l_chk, tf=tf, alloc=alloc
        )
        evt = self._run_stage2_upward(tf=tf, alloc=alloc, evt=evt)
        if snaps is not None:
            snaps["proxy_q_upward"] = self._dump_proxy_shards_host(
                self._proxy_q_shards, transform=tf, wait_for=[evt]
            )

        evt, hw = self._run_stage3_and_4_pw(tf=tf, alloc=alloc, evt=evt)
        if snaps is not None:
            snaps["proxy_u_pw"] = self._dump_proxy_shards_host(
                self._proxy_u_shards, transform=tf, wait_for=[evt]
            )
        evt = self._run_stage5_downward(tf=tf, alloc=alloc, evt=evt)
        out_p, evt = self._run_stage6_proxy2p(l_chk, tf=tf, alloc=alloc, evt=evt)
        if snaps is not None:
            if evt is not None:
                evt.wait()
            snaps["smooth_potential"] = to_host(self._exec_queue, out_p).copy()

        out_g: list[Any] | None = None
        if return_grad:
            out_g = []
            for ax in range(self.dim):
                evt, hw_g = self._run_stage3_and_4_pw(
                    tf=tf, alloc=alloc, evt=evt, grad_axis=ax
                )
                hw = hw or hw_g
                evt = self._run_stage5_downward(tf=tf, alloc=alloc, evt=evt)
                g_ax, evt = self._run_stage6_proxy2p(
                    l_chk, tf=tf, alloc=alloc, evt=evt
                )
                out_g.append(g_ax)

        if (
            self.precision_mode == "mixed"
            and np.dtype(out_p.dtype) != self.output_accum_dtype
        ):
            if self._is_native_c:
                out_p = np.ascontiguousarray(out_p, dtype=self.output_accum_dtype)
                if out_g is not None:
                    out_g = [
                        np.ascontiguousarray(g, self.output_accum_dtype)
                        for g in out_g
                    ]
            else:
                cl, _ = _require_pyopencl()
                if evt is not None:
                    evt.wait()
                q = self._exec_queue
                out_p = out_p.with_queue(q).astype(self.output_accum_dtype, queue=q)
                evts = list(getattr(out_p, "events", ()))
                if out_g is not None:
                    out_g = [
                        g.with_queue(q).astype(self.output_accum_dtype, queue=q)
                        for g in out_g
                    ]
                    for g in out_g:
                        evts.extend(getattr(g, "events", ()))
                evt = cl.enqueue_marker(q, wait_for=evts or None)

        pot_h = grad_h = None
        if include_local:
            if self.local_evaluator is not None:
                evt = self._run_stage7_external_local(
                    out_p, ch_t, ch_loc, w_t, w_loc, lf_f16,
                    heavy_workspace=hw, tf=tf, alloc=alloc, evt=evt,
                    out_grad_tree=out_g,
                )
            else:
                if self.volume_projection:
                    raise ValueError(
                        "volume_projection=True requires a local_evaluator"
                    )
                if evt is not None:
                    evt.wait()
                q_src = ch_loc if ch_loc is not None else ch_t
                q_h = to_host(self._exec_queue, q_src)
                if w_t is not None:
                    w_src = w_loc if w_loc is not None else w_t
                    q_h = q_h * to_host(self._exec_queue, w_src)[None, :]
                pot_h = (
                    to_host(self._exec_queue, out_p)
                    + self._eval_local_direct_impl(q_h)
                )
                if out_g is not None:
                    g_sm = np.stack(
                        [to_host(self._exec_queue, g) for g in out_g], axis=0
                    )
                    grad_h = g_sm + self._eval_local_direct_impl(q_h, grad=True)

        if snaps is not None:
            if pot_h is None and evt is not None:
                evt.wait()
            snaps["total_potential"] = (
                pot_h if pot_h is not None else to_host(self._exec_queue, out_p)
            ).copy()
            if act_tr:
                self._record_precision_trace(
                    snaps, charges, q_weights=q_weights, in_tree_order=in_tree_order,
                    include_local=include_local, transform=tf,
                )

        pot_res = self._finalize_tree_output(
            pot_h if pot_h is not None else out_p, in_tree_order=in_tree_order,
            is_1d_input=is_1d, out_ret_dtype=out_dt,
            return_device=return_device, tf=tf, evt=evt,
        )
        if not return_grad:
            return pot_res
        assert out_g is not None
        g_list = [
            self._finalize_tree_output(
                grad_h[ax] if grad_h is not None else out_g[ax],
                in_tree_order=in_tree_order, is_1d_input=is_1d,
                out_ret_dtype=out_dt, return_device=False, tf=tf, evt=evt,
            )
            for ax in range(self.dim)
        ]
        g_arr = np.ascontiguousarray(np.stack(g_list, axis=0), dtype=out_dt)
        return pot_res, self._maybe_to_device(g_arr, return_device)

    def evaluate_with_grad(
        self,
        charges: pyopencl.array.Array | np.ndarray,
        *,
        q_weights: pyopencl.array.Array | np.ndarray | None = None,
        in_tree_order: bool = False,
        include_local: bool = True,
        transform: str | None = None,
        return_device: bool = False,
        return_work_dtype: bool | None = None,
    ) -> tuple[Any, Any]:
        """Evaluate both potential and gradient ``(pot, grad)`` for *charges*."""
        return self.evaluate(
            charges, q_weights=q_weights, in_tree_order=in_tree_order,
            include_local=include_local, return_grad=True, transform=transform,
            return_device=return_device, return_work_dtype=return_work_dtype,
        )

    def _run_batch_chunk(
        self, ch_chk: Any, ch_loc_chk: Any | None, w_d: Any | None,
        w_loc_d: Any | None, *, k_batch: int, include_local: bool, tf: str,
    ) -> tuple[Any | None, np.ndarray | None, Any]:
        """Execute Stages 1-7 for a ``(k_batch * n_in, n_pts)`` batch chunk."""
        cl, _ = _require_pyopencl()
        q, alloc = self._exec_queue, self._mem_pool
        b_lf = (
            2 * k_batch * max(self.n_in, self.n_out)
            * (max(self.q_order, self.n_proxy) ** self.dim)
            * self.proxy_dtype.itemsize
        )
        l_chk = max(1, self.max_workspace_bytes // max(1, b_lf))
        orig = (
            self._proxy_q_shards, self._proxy_u_shards,
            self._proxy_q_scales, self._proxy_u_scales,
        )
        (
            self._proxy_q_shards, self._proxy_u_shards,
            self._proxy_q_scales, self._proxy_u_scales,
        ) = self._get_batch_proxy_shards(k_batch)
        try:
            evt, lf_f16, _ = self._run_stage1_p2proxy(
                ch_chk, w_d, l_chk, tf=tf, alloc=alloc, n_rhs=k_batch
            )
            evt = self._run_stage2_upward(tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch)
            evt, hw = self._run_stage3_and_4_pw(
                tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch
            )
            evt = self._run_stage5_downward(
                tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch
            )
            out_p, evt = self._run_stage6_proxy2p(
                l_chk, tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch
            )
        finally:
            (
                self._proxy_q_shards, self._proxy_u_shards,
                self._proxy_q_scales, self._proxy_u_scales,
            ) = orig

        if (
            self.precision_mode == "mixed"
            and np.dtype(out_p.dtype) != self.output_accum_dtype
        ):
            evt.wait()
            out_p = out_p.with_queue(q).astype(self.output_accum_dtype, queue=q)
            ev_p = getattr(out_p, "events", None) or None
            evt = cl.enqueue_marker(q, wait_for=ev_p)

        pot_h: np.ndarray | None = None
        if include_local:
            if self.local_evaluator is not None:
                evt = self._run_stage7_external_local(
                    out_p, ch_chk, ch_loc_chk, w_d, w_loc_d, lf_f16,
                    heavy_workspace=hw, tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch,
                )
            else:
                if self.volume_projection:
                    raise ValueError(
                        "volume_projection=True requires a local_evaluator"
                    )
                evt.wait()
                c_src = ch_loc_chk if ch_loc_chk is not None else ch_chk
                qh = c_src.get(queue=q).reshape(k_batch, self.n_in, self.n_pts)
                if w_d is not None:
                    w_src = w_loc_d if w_loc_d is not None else w_d
                    qh = qh * w_src.get(queue=q)[None, None, :]
                loc_h = self._eval_local_direct_impl(qh, is_batch=True)
                pot_h = (
                    out_p.get(queue=q).reshape(k_batch, self.n_out, self.n_pts)
                    + loc_h
                ).reshape(k_batch * self.n_out, self.n_pts)
        return (None if pot_h is not None else out_p), pot_h, evt

    def evaluate_batch(
        self,
        charges_batch: pyopencl.array.Array | np.ndarray,
        *,
        rhs_axis: int = 0,
        q_weights: pyopencl.array.Array | np.ndarray | None = None,
        in_tree_order: bool = False,
        include_local: bool = True,
        transform: str | None = None,
        return_device: bool = False,
        return_work_dtype: bool | None = None,
        max_k_chunk: int | None = None,
    ) -> Any:
        """Evaluate the DMK potential simultaneously for ``K`` source densities."""
        is_dev = _is_cl_array(charges_batch)
        q_raw: Any = (
            to_host(self.queue, charges_batch)
            if (self._is_native_c and is_dev)
            else (charges_batch if is_dev else np.asarray(charges_batch))
        )
        in_dt = np.dtype(q_raw.dtype)
        if rhs_axis not in (0, -1) and rhs_axis != q_raw.ndim - 1:
            raise ValueError(f"rhs_axis must be 0 or -1, got {rhs_axis!r}")
        tr = rhs_axis != 0
        leaf_3d = False
        if self.n_in == 1:
            if q_raw.ndim == 2:
                if int(q_raw.shape[0 if tr else 1]) != self.n_pts:
                    raise ValueError(f"charges_batch shape {q_raw.shape} mismatch")
                n_rhs = int(q_raw.shape[1 if tr else 0])
            elif q_raw.ndim == 3 and self.n_leaves * self.n_q == self.n_pts:
                sh2 = tuple(
                    int(s) for s in (q_raw.shape[:2] if tr else q_raw.shape[1:])
                )
                if sh2 != (self.n_leaves, self.n_q):
                    raise ValueError(f"charges_batch shape {q_raw.shape} mismatch")
                n_rhs, leaf_3d = int(q_raw.shape[2 if tr else 0]), True
            else:
                raise ValueError(f"unexpected scalar batch shape {q_raw.shape}")
        else:
            sh2 = tuple(int(s) for s in (q_raw.shape[:2] if tr else q_raw.shape[1:]))
            if q_raw.ndim != 3 or sh2 != (self.n_in, self.n_pts):
                raise ValueError(f"unexpected vector batch shape {q_raw.shape}")
            n_rhs = int(q_raw.shape[2 if tr else 0])

        eff_rw = (
            self.return_work_dtype
            if return_work_dtype is None else bool(return_work_dtype)
        )
        out_dt = self._resolve_out_ret_dtype(in_dt, eff_rw)

        def _restore(a2: Any, *, dev_flag: bool) -> Any:
            q = self._exec_queue
            if self.n_in == 1 and self.n_out == 1 and not leaf_3d:
                if not tr:
                    return a2.reshape(n_rhs, self.n_pts)
                arr_t = np.ascontiguousarray(
                    (a2.get(queue=q) if dev_flag else a2).T
                )
                return (
                    _require_pyopencl()[1].to_device(q, arr_t)
                    if dev_flag else arr_t
                )
            sh3 = (
                (n_rhs, self.n_leaves, self.n_q)
                if (self.n_in == 1 and self.n_out == 1)
                else (n_rhs, self.n_out, self.n_pts)
            )
            o3 = a2.reshape(*sh3)
            if not tr:
                return o3
            mv = np.ascontiguousarray(
                np.moveaxis(o3.get(queue=q) if dev_flag else o3, 0, -1)
            )
            return _require_pyopencl()[1].to_device(q, mv) if dev_flag else mv

        if n_rhs == 0:
            empty = np.empty((0, self.n_pts), dtype=out_dt)
            return self._maybe_to_device(
                _restore(empty, dev_flag=False), return_device
            )

        if self._is_native_c:
            ak = np.moveaxis(q_raw, -1, 0) if tr else q_raw
            outs = [
                np.asarray(
                    self.evaluate(
                        ak[k].reshape(self.n_pts) if leaf_3d else ak[k],
                        q_weights=q_weights, in_tree_order=in_tree_order,
                        include_local=include_local, transform=transform,
                        return_device=False, return_work_dtype=return_work_dtype,
                    )
                )
                for k in range(n_rhs)
            ]
            stk = np.stack(outs, axis=0).reshape(n_rhs * self.n_out, self.n_pts)
            return self._maybe_to_device(
                _restore(stk, dev_flag=False), return_device
            )

        cl, cla = _require_pyopencl()
        tf = self.transform if transform is None else transform
        q, alloc = self._exec_queue, self._mem_pool
        if is_dev:
            q_2d: Any = (
                np.ascontiguousarray(
                    np.moveaxis(q_raw.get(queue=q), -1, 0).reshape(
                        n_rhs * self.n_in, self.n_pts
                    )
                )
                if tr
                else ensure_contiguous_device(q, q_raw).reshape(
                    n_rhs * self.n_in, self.n_pts
                )
            )
        else:
            src = np.moveaxis(np.asarray(q_raw), -1, 0) if tr else np.asarray(q_raw)
            q_2d = np.ascontiguousarray(src.reshape(n_rhs * self.n_in, self.n_pts))

        fb = self._maybe_dynamic_range_fallback(q_2d, record_trace=False)
        if fb is not None:
            return fb.evaluate_batch(
                charges_batch, rhs_axis=rhs_axis, q_weights=q_weights,
                in_tree_order=in_tree_order, include_local=include_local,
                transform=tf, return_device=return_device,
                return_work_dtype=eff_rw, max_k_chunk=max_k_chunk,
            )

        t_dt = self.complex_dtype if self.is_complex else self.real_dtype
        l_dt = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed" else None
        )
        ch_t, ch_loc = self._coerce_to_tree_dev(
            q_2d, in_tree_order=in_tree_order,
            expected_shape=(n_rhs * self.n_in, self.n_pts),
            target_dtype=t_dt, local_dtype=l_dt, tf=tf, alloc=alloc,
            name="charges_batch",
        )
        w_t, w_loc = self._coerce_weights(
            q_weights, in_tree_order=in_tree_order, tf=tf, alloc=alloc
        )
        k_chk = self._choose_k_chunk(n_rhs, max_k_chunk=max_k_chunk)
        if k_chk >= n_rhs:
            od_all, oh_all, evt = self._run_batch_chunk(
                ch_t, ch_loc, w_t, w_loc, k_batch=n_rhs,
                include_local=include_local, tf=tf,
            )
        else:
            dev_ok = self.local_evaluator is not None or not include_local
            adt = (
                self.output_accum_dtype
                if self.precision_mode == "mixed" else self.proxy_dtype
            )
            od_all = (
                cla.empty(q, (n_rhs * self.n_out, self.n_pts), adt)
                if dev_ok else None
            )
            oh_all = (
                None if dev_ok else np.empty((n_rhs * self.n_out, self.n_pts), t_dt)
            )
            evt = None
            for k0 in range(0, n_rhs, k_chk):
                k1 = min(n_rhs, k0 + k_chk)
                s0, s1 = k0 * self.n_in, k1 * self.n_in
                sub_l = None if ch_loc is None else ch_loc[s0:s1]
                sd, sh, evt = self._run_batch_chunk(
                    ch_t[s0:s1], sub_l, w_t, w_loc,
                    k_batch=k1 - k0, include_local=include_local, tf=tf,
                )
                if od_all is not None:
                    assert sd is not None
                    dsl = od_all[k0 * self.n_out : k1 * self.n_out]
                    evt = cl.enqueue_copy(
                        q, dsl.base_data, sd.base_data, dst_offset=dsl.offset,
                        src_offset=sd.offset, byte_count=sd.nbytes, wait_for=[evt],
                    )
                else:
                    assert oh_all is not None
                    if sh is not None:
                        oh_all[k0 * self.n_out : k1 * self.n_out] = sh
                    else:
                        assert sd is not None
                        evt.wait()
                        oh_all[k0 * self.n_out : k1 * self.n_out] = sd.get(queue=q)

        if oh_all is None:
            assert od_all is not None
            attach_event(od_all, evt)
            if return_device:
                if in_tree_order:
                    oc = (
                        od_all if np.dtype(od_all.dtype) == out_dt
                        else od_all.with_queue(q).astype(out_dt, queue=q)
                    )
                    out_r = _restore(oc, dev_flag=True)
                    attach_event(out_r, evt)
                    return out_r
                if self.n_pts < (1 << 31):
                    wlist = [evt] if evt is not None else None
                    ou, pev = self._permute_channels_device(
                        od_all, self._get_sorted_target_ids_dev(),
                        out_dtype=out_dt, transform=tf, wait_for=wlist,
                    )
                    out_r = _restore(ou, dev_flag=True)
                    attach_event(out_r, pev)
                    return out_r
            oh_all = od_all.get(queue=q)

        pot = oh_all if in_tree_order else oh_all[:, self.sorted_target_ids_host]
        if np.dtype(pot.dtype) != out_dt:
            pot = pot.astype(out_dt, copy=False)
        return self._maybe_to_device(_restore(pot, dev_flag=False), return_device)

    def solve_batch(self, charges_batch: Any, **kwargs: Any) -> Any:
        """Alias for :meth:`evaluate_batch`."""
        return self.evaluate_batch(charges_batch, **kwargs)

    def __call__(self, charges: Any, **kwargs: Any) -> Any:
        """Evaluate single-RHS or batched multi-RHS source densities."""
        arr = charges if _is_cl_array(charges) else np.asarray(charges)
        is_s = arr.ndim == 1 or (
            self.n_in > 1 and arr.ndim == 2
            and tuple(int(s) for s in arr.shape) == (self.n_in, self.n_pts)
        )
        if is_s and "rhs_axis" not in kwargs and "max_k_chunk" not in kwargs:
            return self.evaluate(charges, **kwargs)
        return self.evaluate_batch(charges, **kwargs)

    def _record_precision_trace(
        self, snaps: dict[str, np.ndarray], charges: Any, *,
        q_weights: Any | None, in_tree_order: bool, include_local: bool,
        transform: str,
    ) -> None:
        """Compare *snaps* against an FP64 reference and store trace."""
        if self.precision_mode == "fp64":
            ref = snaps
        else:
            ref = {}
            self._get_fp64_trace_ref_solver().evaluate(
                charges, q_weights=q_weights, in_tree_order=in_tree_order,
                include_local=include_local, transform=transform,
                return_device=False, trace_precision=False, _stage_snapshots=ref,
            )
        sd = self.precision_report.stage_dtypes
        smap = {
            "proxy_q_upward": sd.get("upward", "unknown"),
            "proxy_u_pw": sd.get("pw_translate", "unknown"),
            "smooth_potential": sd.get("proxy2p", "unknown"),
            "total_potential": sd.get("output_accum", "unknown"),
        }
        entries = []
        for nm, dt_s in smap.items():
            if nm in snaps and nm in ref:
                rl2, mabs, rn = compute_stage_rel_l2(snaps[nm], ref[nm])
                entries.append(
                    PrecisionStageError(
                        stage=nm, dtype=dt_s, rel_l2_vs_fp64=rl2,
                        max_abs_vs_fp64=mabs, ref_l2_norm=rn,
                    )
                )
        self.last_precision_trace = PrecisionTrace(
            report=self.precision_report, stages=entries,
            table_bytes=self.proxy_memory_bytes,
            fp64_table_bytes=self.fp64_proxy_memory_bytes,
            dynamic_range_safety_margin=self._last_safety_margin,
            fallback_reason=self.precision_report.fallback_reason,
        )
