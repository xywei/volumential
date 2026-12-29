# SPDX-License-Identifier: MIT
"""Public DMKBoxTreeSolver evaluation, batching, and precision-trace entrypoints."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import (
    attach_event,
    ensure_contiguous_device,
)
from volumential._runtime.precision import (
    PrecisionReport,
    PrecisionStageError,
    PrecisionTrace,
    compute_stage_rel_l2,
    resolve_precision,
)
from volumential.dmk.solver._device_cache import (
    _is_cl_array,
    _require_pyopencl,
)
from volumential.dmk.solver._solver_stages import _DMKSolverStagesBase


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class DMKBoxTreeSolver(_DMKSolverStagesBase):
    """Device-resident multilevel DMK solver on a Volumential boxtree.

    Evaluates scalar (Laplace, Yukawa, Helmholtz) and vector/dyadic (Stokes,
    Maxwell) potentials across uniform or 2:1 graded adaptive 2D/3D boxtrees
    with optional precision-adaptive FP32/FP16/mixed execution and memory-bounded
    leaf streaming and plane-wave slab/CSR chunking."""

    def evaluate(
        self,
        charges: pyopencl.array.Array | np.ndarray,
        *,
        q_weights: pyopencl.array.Array | np.ndarray | None = None,
        in_tree_order: bool = False,
        include_local: bool = True,
        transform: str | None = None,
        return_device: bool = False,
        return_work_dtype: bool | None = None,
        trace_precision: bool | None = None,
        _stage_snapshots: dict[str, np.ndarray] | None = None,
    ) -> pyopencl.array.Array | np.ndarray:
        """Evaluate the DMK potential for input *charges*."""
        if self.backend == "loopty-c":
            from volumential.dmk._native_c import eval_dmk_solver_native_c

            return eval_dmk_solver_native_c(
                self,
                charges,
                q_weights=q_weights,
                in_tree_order=in_tree_order,
                include_local=include_local,
                return_device=return_device,
                return_work_dtype=return_work_dtype,
                trace_precision=trace_precision,
                _stage_snapshots=_stage_snapshots,
            )
        cl, cla = _require_pyopencl()
        tf = self.transform if transform is None else transform
        queue = self.queue
        alloc = self._mem_pool
        eff_return_work = (
            self.return_work_dtype
            if return_work_dtype is None
            else bool(return_work_dtype)
        )
        active_trace = (
            self.trace_precision
            if trace_precision is None
            else bool(trace_precision)
        ) and _stage_snapshots is None
        snaps: dict[str, np.ndarray] | None = (
            _stage_snapshots
            if _stage_snapshots is not None
            else ({} if active_trace else None)
        )

        # Normalize input shape to (n_in, n_pts) and resolve output dtype
        is_1d_input = False
        q_in: pyopencl.array.Array | np.ndarray = (
            charges if isinstance(charges, cla.Array) else np.asarray(charges)
        )
        in_dtype_orig = np.dtype(q_in.dtype)
        if q_in.ndim == 1:
            if self.n_in != 1:
                raise ValueError(f"1D charges require n_in=1, got n_in={self.n_in}")
            is_1d_input = True
            q_in = q_in.reshape(1, self.n_pts)

        # Runtime dynamic-range / overflow safety guard for host inputs in narrow
        # modes
        if (
            not isinstance(q_in, cla.Array)
            and self.precision_mode in ("fp16", "fp32", "mixed")
            and _stage_snapshots is None
        ):
            dr = self.precision_policy.check_dynamic_range(q_in, per_box=True)
            self._last_safety_margin = dr.safety_margin
            if self.precision_policy.allow_fallback:
                need_fp64 = (not dr.fp32_safe) and dr.reason != "nonfinite_values"
                need_fp32 = (
                    self.precision_mode == "fp16"
                    and not dr.fp16_safe
                    and dr.fp32_safe
                )
                if need_fp64 or need_fp32:
                    fb_mode = "fp64" if need_fp64 else "fp32"
                    fb_solver = (
                        self._get_fp64_trace_ref_solver()
                        if need_fp64
                        else self._get_fp32_fallback_solver()
                    )
                    fb_rep = resolve_precision(
                        fb_mode,
                        eps=self.precision_report.eps,
                        has_fp16=False,
                        is_complex=self.is_complex,
                        policy=self.precision_policy,
                    )
                    fb_report = PrecisionReport(
                        requested=self.precision_report.requested,
                        resolved=fb_rep.resolved,
                        work_real_dtype=fb_rep.work_real_dtype,
                        work_complex_dtype=fb_rep.work_complex_dtype,
                        storage_dtype=fb_rep.storage_dtype,
                        vram_ratio_vs_fp64=fb_rep.vram_ratio_vs_fp64,
                        stage_dtypes=fb_rep.stage_dtypes,
                        eps=self.precision_report.eps,
                        source="fallback_dynamic_range",
                        dynamic_range_safety_margin=dr.safety_margin,
                        fallback_reason=dr.reason,
                    )
                    self.last_precision_trace = PrecisionTrace(
                        report=fb_report,
                        table_bytes=fb_solver.proxy_memory_bytes,
                        fp64_table_bytes=self.fp64_proxy_memory_bytes,
                        dynamic_range_safety_margin=dr.safety_margin,
                        fallback_reason=dr.reason,
                    )
                    return fb_solver.evaluate(
                        charges,
                        q_weights=q_weights,
                        in_tree_order=in_tree_order,
                        include_local=include_local,
                        transform=tf,
                        return_device=return_device,
                        return_work_dtype=eff_return_work,
                        trace_precision=False,
                    )

        in_is_narrow = in_dtype_orig in (
            np.dtype(np.float16),
            np.dtype(np.float32),
            np.dtype(np.complex64),
        )
        if self.precision_mode == "fp64" or eff_return_work:
            out_ret_dtype = self.proxy_dtype
        elif in_is_narrow:
            out_ret_dtype = np.dtype(np.complex64 if self.is_complex else np.float32)
        else:
            out_ret_dtype = np.dtype(
                np.complex128 if self.is_complex else np.float64
            )

        target_in_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        local_in_dtype = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed"
            else None
        )
        charges_tree_dev, charges_local_tree_dev = self._coerce_to_tree_dev(
            q_in,
            in_tree_order=in_tree_order,
            expected_shape=(self.n_in, self.n_pts),
            target_dtype=target_in_dtype,
            local_dtype=local_in_dtype,
            tf=tf,
            alloc=alloc,
            name="charges",
        )

        weights_tree_dev: pyopencl.array.Array | None = None
        weights_local_tree_dev: pyopencl.array.Array | None = None
        if q_weights is not None:
            weights_tree_dev, weights_local_tree_dev = self._coerce_to_tree_dev(
                q_weights,
                in_tree_order=in_tree_order,
                expected_shape=(self.n_pts,),
                target_dtype=self.real_dtype,
                local_dtype=np.dtype(np.float64)
                if self.precision_mode == "mixed"
                else None,
                tf=tf,
                alloc=alloc,
                name="q_weights",
                flatten_1d=True,
            )
        elif self.volume_projection:
            weights_tree_dev = self._default_gl_weights_tree_dev

        bytes_per_leaf_work = (
            2
            * max(self.n_in, self.n_out)
            * (max(self.q_order, self.n_proxy) ** self.dim)
            * self.proxy_dtype.itemsize
        )
        leaf_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_leaf_work))

        # Stages 1-6: P2Proxy -> Upward -> Root & Diff PW -> Downward -> Proxy2P
        evt, leaf_f16, _ = self._run_stage1_p2proxy(
            charges_tree_dev, weights_tree_dev, leaf_chunk, tf=tf, alloc=alloc
        )
        evt = self._run_stage2_upward(tf=tf, alloc=alloc, evt=evt)
        if snaps is not None:
            snaps["proxy_q_upward"] = self._dump_proxy_shards_host(
                self._proxy_q_shards, transform=tf, wait_for=[evt]
            )

        evt, heavy_workspace = self._run_stage3_and_4_pw(tf=tf, alloc=alloc, evt=evt)
        if snaps is not None:
            snaps["proxy_u_pw"] = self._dump_proxy_shards_host(
                self._proxy_u_shards, transform=tf, wait_for=[evt]
            )

        evt = self._run_stage5_downward(tf=tf, alloc=alloc, evt=evt)
        out_pot_tree_dev, evt = self._run_stage6_proxy2p(
            leaf_chunk, tf=tf, alloc=alloc, evt=evt
        )
        if snaps is not None:
            evt.wait()
            snaps["smooth_potential"] = out_pot_tree_dev.get(queue=queue)

        if (
            self.precision_mode == "mixed"
            and np.dtype(out_pot_tree_dev.dtype) != self.output_accum_dtype
        ):
            evt.wait()
            out_pot_tree_dev = out_pot_tree_dev.with_queue(queue).astype(
                self.output_accum_dtype, queue=queue
            )
            evt = cl.enqueue_marker(
                queue, wait_for=getattr(out_pot_tree_dev, "events", None) or None
            )

        # Stage 7: Leaf local residual G_local on List 1
        pot_tree_host: np.ndarray | None = None
        if include_local:
            if self.local_evaluator is not None:
                evt = self._run_stage7_external_local(
                    out_pot_tree_dev,
                    charges_tree_dev,
                    charges_local_tree_dev,
                    weights_tree_dev,
                    weights_local_tree_dev,
                    leaf_f16,
                    heavy_workspace=heavy_workspace,
                    tf=tf,
                    alloc=alloc,
                    evt=evt,
                )
            else:
                if self.volume_projection:
                    raise ValueError(
                        "volume_projection=True requires a volume-consistent "
                        "local_evaluator "
                        "(such as BoxDMKLocalEvaluator) when include_local=True; "
                        "pass "
                        "include_local=False to evaluate only the smooth volume pass"
                    )
                evt.wait()
                local_q_dev = (
                    charges_local_tree_dev
                    if charges_local_tree_dev is not None
                    else charges_tree_dev
                )
                q_host = local_q_dev.get(queue=queue)
                if weights_tree_dev is not None:
                    w_ref = (
                        weights_local_tree_dev
                        if weights_local_tree_dev is not None
                        else weights_tree_dev
                    )
                    q_host = q_host * w_ref.get(queue=queue)[None, :]
                pot_tree_host = out_pot_tree_dev.get(
                    queue=queue
                ) + self._eval_local_direct(q_host)

        del leaf_f16

        if snaps is not None:
            if pot_tree_host is None:
                evt.wait()
                snaps["total_potential"] = out_pot_tree_dev.get(queue=queue)
            else:
                snaps["total_potential"] = pot_tree_host.copy()
            if active_trace:
                self._record_precision_trace(
                    snaps,
                    charges,
                    q_weights=q_weights,
                    in_tree_order=in_tree_order,
                    include_local=include_local,
                    transform=tf,
                )

        if pot_tree_host is None:
            attach_event(out_pot_tree_dev, evt)
            if return_device:
                if in_tree_order:
                    out_cast = (
                        out_pot_tree_dev
                        if np.dtype(out_pot_tree_dev.dtype) == out_ret_dtype
                        else out_pot_tree_dev.with_queue(queue).astype(
                            out_ret_dtype, queue=queue
                        )
                    )
                    out_ret = (
                        out_cast.reshape(self.n_pts)
                        if (is_1d_input and self.n_out == 1)
                        else out_cast
                    )
                    attach_event(out_ret, evt)
                    return out_ret
                if self.n_pts < (1 << 31):
                    out_user, perm_evt = self._permute_channels_device(
                        out_pot_tree_dev,
                        self._get_sorted_target_ids_dev(),
                        out_dtype=out_ret_dtype,
                        transform=tf,
                        wait_for=[evt],
                    )
                    out_ret = (
                        out_user.reshape(self.n_pts)
                        if (is_1d_input and self.n_out == 1)
                        else out_user
                    )
                    attach_event(out_ret, perm_evt)
                    return out_ret
            pot_tree_host = out_pot_tree_dev.get(queue=queue)

        pot_out = (
            pot_tree_host
            if in_tree_order
            else pot_tree_host[:, self.sorted_target_ids_host]
        )
        if np.dtype(pot_out.dtype) != out_ret_dtype:
            pot_out = pot_out.astype(out_ret_dtype, copy=False)
        if is_1d_input and self.n_out == 1:
            pot_out = pot_out.reshape(self.n_pts)
        if return_device:
            return cla.to_device(queue, np.ascontiguousarray(pot_out))
        return pot_out

    def _run_batch_chunk(
        self,
        charges_tree_chunk: pyopencl.array.Array,
        charges_local_chunk: pyopencl.array.Array | None,
        weights_tree_dev: pyopencl.array.Array | None,
        weights_local_tree_dev: pyopencl.array.Array | None,
        *,
        k_batch: int,
        include_local: bool,
        tf: str,
    ) -> tuple[pyopencl.array.Array | None, np.ndarray | None, cl.Event]:
        """Execute Stages 1-7 for a contiguous ``(k_batch * n_in, n_pts)`` batch
        chunk.
        """
        cl, _ = _require_pyopencl()
        queue = self.queue
        alloc = self._mem_pool
        bytes_per_leaf_work = (
            2
            * k_batch
            * max(self.n_in, self.n_out)
            * (max(self.q_order, self.n_proxy) ** self.dim)
            * self.proxy_dtype.itemsize
        )
        leaf_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_leaf_work))

        orig_state = (
            self._proxy_q_shards,
            self._proxy_u_shards,
            self._proxy_q_scales,
            self._proxy_u_scales,
        )
        b_q, b_u, b_qs, b_us = self._get_batch_proxy_shards(k_batch)
        self._proxy_q_shards = b_q
        self._proxy_u_shards = b_u
        self._proxy_q_scales = b_qs
        self._proxy_u_scales = b_us
        try:
            evt, leaf_f16, _ = self._run_stage1_p2proxy(
                charges_tree_chunk,
                weights_tree_dev,
                leaf_chunk,
                tf=tf,
                alloc=alloc,
                n_rhs=k_batch,
            )
            evt = self._run_stage2_upward(tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch)
            evt, heavy_workspace = self._run_stage3_and_4_pw(
                tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch
            )
            evt = self._run_stage5_downward(
                tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch
            )
            out_pot_tree_dev, evt = self._run_stage6_proxy2p(
                leaf_chunk, tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch
            )
        finally:
            (
                self._proxy_q_shards,
                self._proxy_u_shards,
                self._proxy_q_scales,
                self._proxy_u_scales,
            ) = orig_state

        if (
            self.precision_mode == "mixed"
            and np.dtype(out_pot_tree_dev.dtype) != self.output_accum_dtype
        ):
            evt.wait()
            out_pot_tree_dev = out_pot_tree_dev.with_queue(queue).astype(
                self.output_accum_dtype, queue=queue
            )
            evt = cl.enqueue_marker(
                queue, wait_for=getattr(out_pot_tree_dev, "events", None) or None
            )

        pot_tree_host: np.ndarray | None = None
        if include_local:
            if self.local_evaluator is not None:
                evt = self._run_stage7_external_local(
                    out_pot_tree_dev,
                    charges_tree_chunk,
                    charges_local_chunk,
                    weights_tree_dev,
                    weights_local_tree_dev,
                    leaf_f16,
                    heavy_workspace=heavy_workspace,
                    tf=tf,
                    alloc=alloc,
                    evt=evt,
                    n_rhs=k_batch,
                )
            else:
                if self.volume_projection:
                    raise ValueError(
                        "volume_projection=True requires a volume-consistent "
                        "local_evaluator "
                        "(such as BoxDMKLocalEvaluator) when include_local=True; "
                        "pass "
                        "include_local=False to evaluate only the smooth volume pass"
                    )
                evt.wait()
                local_q_dev = (
                    charges_local_chunk
                    if charges_local_chunk is not None
                    else charges_tree_chunk
                )
                q_host = local_q_dev.get(queue=queue).reshape(
                    k_batch, self.n_in, self.n_pts
                )
                if weights_tree_dev is not None:
                    w_ref = (
                        weights_local_tree_dev
                        if weights_local_tree_dev is not None
                        else weights_tree_dev
                    )
                    q_host = q_host * w_ref.get(queue=queue)[None, None, :]
                pot_tree_host = (
                    out_pot_tree_dev.get(queue=queue).reshape(
                        k_batch, self.n_out, self.n_pts
                    )
                    + self._eval_local_direct_batch(q_host)
                ).reshape(k_batch * self.n_out, self.n_pts)

        del leaf_f16
        return (
            (None if pot_tree_host is not None else out_pot_tree_dev),
            pot_tree_host,
            evt,
        )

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
    ) -> pyopencl.array.Array | np.ndarray:
        """Evaluate the DMK potential simultaneously for ``K`` source densities.

        Accepted shapes for *charges_batch*:

        - Scalar kernels (``n_in == 1``): ``(K, n_pts)`` (``rhs_axis=0``),
          ``(n_pts, K)`` (``rhs_axis=-1``), ``(K, n_leaves, n_q)``
          (``rhs_axis=0``), or ``(n_leaves, n_q, K)`` (``rhs_axis=-1``) when
          ``n_leaves * n_q == n_pts``.
        - Vector/dyadic kernels (``n_in > 1``): ``(K, n_in, n_pts)``
          (``rhs_axis=0``) or ``(n_in, n_pts, K)`` (``rhs_axis=-1``).

        Returns an array with the matching batch layout and ``n_out`` output
        channels (omitting the channel axis when ``n_in == n_out == 1``).
        """
        if self.backend == "loopty-c" and self.queue is None:
            if return_device:
                _require_pyopencl()
                raise ValueError(
                    "return_device=True requires an OpenCL command queue."
                )
            arr_h = np.asarray(charges_batch)
            if rhs_axis not in (0, -1) and rhs_axis != arr_h.ndim - 1:
                raise ValueError(
                    f"rhs_axis must be 0 or -1 (trailing), got {rhs_axis!r}"
                )
            trailing = rhs_axis != 0
            leaf_3d = (
                self.n_in == 1
                and arr_h.ndim == 3
                and self.n_leaves * self.n_q == self.n_pts
            )
            arr_k_first = np.moveaxis(arr_h, -1, 0) if trailing else arr_h
            n_rhs_c = int(arr_k_first.shape[0])
            outs = []
            for k_idx in range(n_rhs_c):
                item = (
                    arr_k_first[k_idx].reshape(self.n_pts)
                    if leaf_3d
                    else arr_k_first[k_idx]
                )
                outs.append(
                    np.asarray(
                        self.evaluate(
                            item,
                            q_weights=q_weights,
                            in_tree_order=in_tree_order,
                            include_local=include_local,
                            transform=transform,
                            return_device=False,
                            return_work_dtype=return_work_dtype,
                        )
                    )
                )
            stacked = np.stack(outs, axis=0)
            if leaf_3d and self.n_out == 1:
                stacked = stacked.reshape(n_rhs_c, self.n_leaves, self.n_q)
            return (
                np.ascontiguousarray(np.moveaxis(stacked, 0, -1))
                if trailing
                else np.ascontiguousarray(stacked)
            )

        cl, cla = _require_pyopencl()
        tf = self.transform if transform is None else transform
        queue = self.queue
        alloc = self._mem_pool
        eff_return_work = (
            self.return_work_dtype
            if return_work_dtype is None
            else bool(return_work_dtype)
        )

        is_dev_in = isinstance(charges_batch, cla.Array)
        q_raw: pyopencl.array.Array | np.ndarray = (
            charges_batch if is_dev_in else np.asarray(charges_batch)
        )
        in_dtype_orig = np.dtype(q_raw.dtype)

        if rhs_axis not in (0, -1) and rhs_axis != q_raw.ndim - 1:
            raise ValueError(
                f"rhs_axis must be 0 or -1 (trailing), got {rhs_axis!r}"
            )
        trailing_rhs = rhs_axis != 0

        leaf_3d_mode = False
        if self.n_in == 1:
            if q_raw.ndim == 2:
                expected_pts = q_raw.shape[0] if trailing_rhs else q_raw.shape[1]
                if int(expected_pts) != self.n_pts:
                    raise ValueError(
                        f"charges_batch shape {q_raw.shape} incompatible with "
                        f"n_pts={self.n_pts} "
                        f"for rhs_axis={rhs_axis}"
                    )
                n_rhs = int(q_raw.shape[1] if trailing_rhs else q_raw.shape[0])
            elif q_raw.ndim == 3 and self.n_leaves * self.n_q == self.n_pts:
                if trailing_rhs:
                    if tuple(int(s) for s in q_raw.shape[:2]) != (
                        self.n_leaves,
                        self.n_q,
                    ):
                        raise ValueError(
                            f"charges_batch shape {q_raw.shape} incompatible with "
                            f"(n_leaves={self.n_leaves}, n_q={self.n_q}, K)"
                        )
                    n_rhs = int(q_raw.shape[2])
                else:
                    if tuple(int(s) for s in q_raw.shape[1:]) != (
                        self.n_leaves,
                        self.n_q,
                    ):
                        raise ValueError(
                            f"charges_batch shape {q_raw.shape} incompatible with "
                            f"(K, n_leaves={self.n_leaves}, n_q={self.n_q})"
                        )
                    n_rhs = int(q_raw.shape[0])
                leaf_3d_mode = True
            else:
                raise ValueError(
                    f"scalar evaluate_batch expects 2D (K, {self.n_pts}) / "
                    f"({self.n_pts}, K) "
                    f"or 3D (K, {self.n_leaves}, {self.n_q}) / ({self.n_leaves}, "
                    f"{self.n_q}, K), "
                    f"got shape {q_raw.shape}"
                )
        else:
            if q_raw.ndim != 3:
                raise ValueError(
                    f"vector evaluate_batch expects 3D (K, {self.n_in}, "
                    f"{self.n_pts}) or "
                    f"({self.n_in}, {self.n_pts}, K), got shape {q_raw.shape}"
                )
            if trailing_rhs:
                if tuple(int(s) for s in q_raw.shape[:2]) != (self.n_in, self.n_pts):
                    raise ValueError(
                        f"charges_batch shape {q_raw.shape} incompatible with "
                        f"(n_in={self.n_in}, n_pts={self.n_pts}, K)"
                    )
                n_rhs = int(q_raw.shape[2])
            else:
                if tuple(int(s) for s in q_raw.shape[1:]) != (self.n_in, self.n_pts):
                    raise ValueError(
                        f"charges_batch shape {q_raw.shape} incompatible with "
                        f"(K, n_in={self.n_in}, n_pts={self.n_pts})"
                    )
                n_rhs = int(q_raw.shape[0])

        in_is_narrow = in_dtype_orig in (
            np.dtype(np.float16),
            np.dtype(np.float32),
            np.dtype(np.complex64),
        )
        if self.precision_mode == "fp64" or eff_return_work:
            out_ret_dtype = self.proxy_dtype
        elif in_is_narrow:
            out_ret_dtype = np.dtype(np.complex64 if self.is_complex else np.float32)
        else:
            out_ret_dtype = np.dtype(
                np.complex128 if self.is_complex else np.float64
            )

        def _restore_shape(arr_2d: Any, *, is_dev: bool) -> Any:
            if self.n_in == 1 and self.n_out == 1:
                if leaf_3d_mode:
                    out3 = arr_2d.reshape(n_rhs, self.n_leaves, self.n_q)
                    if trailing_rhs:
                        if is_dev:
                            return cla.to_device(
                                queue,
                                np.ascontiguousarray(
                                    np.moveaxis(out3.get(queue=queue), 0, -1)
                                ),
                            )
                        return np.ascontiguousarray(np.moveaxis(out3, 0, -1))
                    return out3
                if trailing_rhs:
                    if is_dev:
                        return cla.to_device(
                            queue, np.ascontiguousarray(arr_2d.get(queue=queue).T)
                        )
                    return np.ascontiguousarray(arr_2d.T)
                return arr_2d.reshape(n_rhs, self.n_pts)
            out3 = arr_2d.reshape(n_rhs, self.n_out, self.n_pts)
            if trailing_rhs:
                if is_dev:
                    return cla.to_device(
                        queue,
                        np.ascontiguousarray(
                            np.moveaxis(out3.get(queue=queue), 0, -1)
                        ),
                    )
                return np.ascontiguousarray(np.moveaxis(out3, 0, -1))
            return out3

        if n_rhs == 0:
            empty_2d = np.empty((0, self.n_pts), dtype=out_ret_dtype)
            res0 = _restore_shape(empty_2d, is_dev=False)
            return (
                cla.to_device(queue, np.ascontiguousarray(res0))
                if return_device
                else res0
            )

        # Normalize to C-contiguous (n_rhs * n_in, n_pts)
        if is_dev_in:
            assert isinstance(q_raw, cla.Array)
            if trailing_rhs:
                q_host_tmp = np.moveaxis(q_raw.get(queue=queue), -1, 0)
                q_2d: pyopencl.array.Array | np.ndarray = np.ascontiguousarray(
                    q_host_tmp.reshape(n_rhs * self.n_in, self.n_pts)
                )
            else:
                q_2d = ensure_contiguous_device(queue, q_raw).reshape(
                    n_rhs * self.n_in, self.n_pts
                )
        else:
            q_np = np.asarray(q_raw)
            if trailing_rhs:
                q_np = np.moveaxis(q_np, -1, 0)
            q_2d = np.ascontiguousarray(q_np.reshape(n_rhs * self.n_in, self.n_pts))

        # Dynamic-range guard for host inputs in narrow precision modes
        if not isinstance(q_2d, cla.Array) and self.precision_mode in (
            "fp16",
            "fp32",
            "mixed",
        ):
            dr = self.precision_policy.check_dynamic_range(q_2d, per_box=True)
            self._last_safety_margin = dr.safety_margin
            if self.precision_policy.allow_fallback:
                need_fp64 = (not dr.fp32_safe) and dr.reason != "nonfinite_values"
                need_fp32 = (
                    self.precision_mode == "fp16"
                    and not dr.fp16_safe
                    and dr.fp32_safe
                )
                if need_fp64 or need_fp32:
                    fb_solver = (
                        self._get_fp64_trace_ref_solver()
                        if need_fp64
                        else self._get_fp32_fallback_solver()
                    )
                    return fb_solver.evaluate_batch(
                        charges_batch,
                        rhs_axis=rhs_axis,
                        q_weights=q_weights,
                        in_tree_order=in_tree_order,
                        include_local=include_local,
                        transform=tf,
                        return_device=return_device,
                        return_work_dtype=eff_return_work,
                        max_k_chunk=max_k_chunk,
                    )

        target_in_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        local_in_dtype = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed"
            else None
        )
        charges_tree_dev, charges_local_tree_dev = self._coerce_to_tree_dev(
            q_2d,
            in_tree_order=in_tree_order,
            expected_shape=(n_rhs * self.n_in, self.n_pts),
            target_dtype=target_in_dtype,
            local_dtype=local_in_dtype,
            tf=tf,
            alloc=alloc,
            name="charges_batch",
        )

        weights_tree_dev: pyopencl.array.Array | None = None
        weights_local_tree_dev: pyopencl.array.Array | None = None
        if q_weights is not None:
            weights_tree_dev, weights_local_tree_dev = self._coerce_to_tree_dev(
                q_weights,
                in_tree_order=in_tree_order,
                expected_shape=(self.n_pts,),
                target_dtype=self.real_dtype,
                local_dtype=np.dtype(np.float64)
                if self.precision_mode == "mixed"
                else None,
                tf=tf,
                alloc=alloc,
                name="q_weights",
                flatten_1d=True,
            )
        elif self.volume_projection:
            weights_tree_dev = self._default_gl_weights_tree_dev

        k_chunk = self._choose_k_chunk(n_rhs, max_k_chunk=max_k_chunk)
        if k_chunk >= n_rhs:
            out_dev_all, out_host_all, evt = self._run_batch_chunk(
                charges_tree_dev,
                charges_local_tree_dev,
                weights_tree_dev,
                weights_local_tree_dev,
                k_batch=n_rhs,
                include_local=include_local,
                tf=tf,
            )
        else:
            out_dev_all = None
            out_host_all = None
            if self.local_evaluator is not None or not include_local:
                accum_dt = (
                    self.output_accum_dtype
                    if self.precision_mode == "mixed"
                    else self.proxy_dtype
                )
                out_dev_all = cla.empty(
                    queue, (n_rhs * self.n_out, self.n_pts), dtype=accum_dt
                )
            else:
                out_host_all = np.empty(
                    (n_rhs * self.n_out, self.n_pts),
                    dtype=self.complex_dtype if self.is_complex else self.real_dtype,
                )
            last_evt: cl.Event | None = None
            for k0 in range(0, n_rhs, k_chunk):
                k1 = min(n_rhs, k0 + k_chunk)
                kc = k1 - k0
                c_sub = charges_tree_dev[k0 * self.n_in : k1 * self.n_in]
                cl_sub = (
                    None
                    if charges_local_tree_dev is None
                    else charges_local_tree_dev[k0 * self.n_in : k1 * self.n_in]
                )
                sub_dev, sub_host, last_evt = self._run_batch_chunk(
                    c_sub,
                    cl_sub,
                    weights_tree_dev,
                    weights_local_tree_dev,
                    k_batch=kc,
                    include_local=include_local,
                    tf=tf,
                )
                if out_dev_all is not None:
                    assert sub_dev is not None
                    dst_slice = out_dev_all[k0 * self.n_out : k1 * self.n_out]
                    last_evt = cl.enqueue_copy(
                        queue,
                        dst_slice.base_data,
                        sub_dev.base_data,
                        dst_offset=dst_slice.offset,
                        src_offset=sub_dev.offset,
                        byte_count=sub_dev.nbytes,
                        wait_for=[last_evt],
                    )
                    del sub_dev
                else:
                    assert out_host_all is not None
                    if sub_host is not None:
                        out_host_all[k0 * self.n_out : k1 * self.n_out] = sub_host
                    else:
                        assert sub_dev is not None
                        last_evt.wait()
                        out_host_all[k0 * self.n_out : k1 * self.n_out] = (
                            sub_dev.get(queue=queue)
                        )
            assert last_evt is not None
            evt = last_evt

        if out_host_all is None:
            assert out_dev_all is not None
            attach_event(out_dev_all, evt)
            if return_device:
                if in_tree_order:
                    out_cast = (
                        out_dev_all
                        if np.dtype(out_dev_all.dtype) == out_ret_dtype
                        else out_dev_all.with_queue(queue).astype(
                            out_ret_dtype, queue=queue
                        )
                    )
                    out_ret = _restore_shape(out_cast, is_dev=True)
                    attach_event(out_ret, evt)
                    return out_ret
                if self.n_pts < (1 << 31):
                    out_user, perm_evt = self._permute_channels_device(
                        out_dev_all,
                        self._get_sorted_target_ids_dev(),
                        out_dtype=out_ret_dtype,
                        transform=tf,
                        wait_for=[evt],
                    )
                    out_ret = _restore_shape(out_user, is_dev=True)
                    attach_event(out_ret, perm_evt)
                    return out_ret
            out_host_all = out_dev_all.get(queue=queue)

        pot_out = (
            out_host_all
            if in_tree_order
            else out_host_all[:, self.sorted_target_ids_host]
        )
        if np.dtype(pot_out.dtype) != out_ret_dtype:
            pot_out = pot_out.astype(out_ret_dtype, copy=False)
        pot_ret = _restore_shape(pot_out, is_dev=False)
        if return_device:
            return cla.to_device(queue, np.ascontiguousarray(pot_ret))
        return pot_ret

    def solve_batch(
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
    ) -> pyopencl.array.Array | np.ndarray:
        """Alias for :meth:`evaluate_batch`."""
        return self.evaluate_batch(
            charges_batch,
            rhs_axis=rhs_axis,
            q_weights=q_weights,
            in_tree_order=in_tree_order,
            include_local=include_local,
            transform=transform,
            return_device=return_device,
            return_work_dtype=return_work_dtype,
            max_k_chunk=max_k_chunk,
        )

    def __call__(
        self,
        charges: pyopencl.array.Array | np.ndarray,
        **kwargs: Any,
    ) -> pyopencl.array.Array | np.ndarray:
        """Evaluate single-RHS or batched multi-RHS source densities.

        Dispatches to :meth:`evaluate` for single-RHS inputs (1D ``(n_pts,)``
        for scalar kernels, or 2D ``(n_in, n_pts)`` for vector kernels) and to
        :meth:`evaluate_batch` for multi-RHS inputs (2D ``(K, n_pts)`` /
        ``(n_pts, K)``, 3D ``(K, n_leaves, n_q)`` / ``(n_leaves, n_q, K)``, or
        3D ``(K, n_in, n_pts)`` / ``(n_in, n_pts, K)``).
        """
        arr = charges if _is_cl_array(charges) else np.asarray(charges)
        is_single = arr.ndim == 1 or (
            self.n_in > 1
            and arr.ndim == 2
            and tuple(int(s) for s in arr.shape) == (self.n_in, self.n_pts)
        )
        if is_single and "rhs_axis" not in kwargs and "max_k_chunk" not in kwargs:
            return self.evaluate(charges, **kwargs)
        return self.evaluate_batch(charges, **kwargs)

    def _record_precision_trace(
        self,
        snaps: dict[str, np.ndarray],
        charges: pyopencl.array.Array | np.ndarray,
        *,
        q_weights: pyopencl.array.Array | np.ndarray | None,
        in_tree_order: bool,
        include_local: bool,
        transform: str,
    ) -> None:
        """Compare *snaps* against an FP64 reference pass and store
        ``last_precision_trace``.
        """
        if self.precision_mode == "fp64":
            ref_snaps = snaps
        else:
            ref_snaps = {}
            self._get_fp64_trace_ref_solver().evaluate(
                charges,
                q_weights=q_weights,
                in_tree_order=in_tree_order,
                include_local=include_local,
                transform=transform,
                return_device=False,
                trace_precision=False,
                _stage_snapshots=ref_snaps,
            )
        stage_dtype_map = {
            "proxy_q_upward": self.precision_report.stage_dtypes.get(
                "upward", "unknown"
            ),
            "proxy_u_pw": self.precision_report.stage_dtypes.get(
                "pw_translate", "unknown"
            ),
            "smooth_potential": self.precision_report.stage_dtypes.get(
                "proxy2p", "unknown"
            ),
            "total_potential": self.precision_report.stage_dtypes.get(
                "output_accum", "unknown"
            ),
        }
        entries = [
            PrecisionStageError(
                stage=name,
                dtype=stage_dtype_map[name],
                **dict(
                    zip(
                        ("rel_l2_vs_fp64", "max_abs_vs_fp64", "ref_l2_norm"),
                        compute_stage_rel_l2(snaps[name], ref_snaps[name]),
                        strict=True,
                    )
                ),
            )
            for name in stage_dtype_map
            if name in snaps and name in ref_snaps
        ]
        self.last_precision_trace = PrecisionTrace(
            report=self.precision_report,
            stages=entries,
            table_bytes=self.proxy_memory_bytes,
            fp64_table_bytes=self.fp64_proxy_memory_bytes,
            dynamic_range_safety_margin=self._last_safety_margin,
            fallback_reason=self.precision_report.fallback_reason,
        )
