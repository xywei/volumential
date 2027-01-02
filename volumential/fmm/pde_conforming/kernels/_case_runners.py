# SPDX-License-Identifier: MIT
# ruff: noqa: N803
"""Case-grouped, streamed, SVD, FP16, and batched case List 1 OpenCL runners."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Schedule, stream_batches
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime.device import choose_gpu_2d_wg, resolve_transform_kind
from volumential._runtime.schedule import select_2d_schedule, specialize_schedule
from volumential.fmm.pde_conforming.kernels import _schedules as _sc
from volumential.fmm.pde_conforming.kernels._plans import (
    _OUTER_ACC_BUDGET_BYTES,
    _STREAM_GEMM_L2_THRESHOLD_BYTES,
    PDEList1StreamPlan,
    PDEList1StreamStep,
    PDEList1SVDFactors,
    _choose_gpu_gemm_list1_params,
    _choose_gpu_tiled_list1_wg,
    _choose_svd_tile_b,
    _is_wg_error,
    _noop_marker,
    _require_pyopencl,
    _resolve_outer_product_params as _choose_gpu_outer_product_params,
    _should_use_streamed_gemm,
)
from volumential.fmm.pde_conforming.kernels._runners import (
    _choose_pde_batch_tile_k,
    _launch_pde_tiled_k,
    _maybe_add_disp_mass,
    _maybe_add_disp_mass_batch,
    _zero_device_buffer,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _launch_outer_stage(
    queue: cl.CommandQueue, wait_for: Sequence[cl.Event] | None,
    chk: tuple[str, ...], auto_ev: bool, base: dict[str, Any], n_col: int,
    bn: int, outer_s: Schedule | None, tail_s: Schedule | None,
    fallback_s: Schedule, *, use_outer: bool, g_key: str, n_key: str, off_key: str,
) -> cl.Event:
    if use_outer and outer_s is not None and bn > 0:
        n_g, rem = divmod(n_col, bn)
        evt = outer_s.launch(
            queue, wait_for=wait_for, checking_once=chk,
            auto_events=(auto_ev and rem == 0), **{g_key: n_g}, **base,
        )
        if rem > 0:
            assert tail_s is not None
            evt = tail_s.launch(
                queue, wait_for=[evt], checking_once=chk, auto_events=auto_ev,
                **{n_key: rem, off_key: n_g * bn}, **base,
            )
        return evt
    return fallback_s.launch(
        queue, wait_for=wait_for, checking_once=chk, auto_events=auto_ev, **base
    )


class _StreamOuterRunner:
    """2D outer-product + remainder-tail case launcher for ``stream_batches``."""

    def __init__(
        self, outer_sched: Schedule, tail_sched: Schedule | None = None,
        n_gh: int = 0, h_main: int = 0, h_rem: int = 0,
    ) -> None:
        self.outer_sched, self.tail_sched = outer_sched, tail_sched
        self.n_gh, self.h_main, self.h_rem = int(n_gh), int(h_main), int(h_rem)

    def launch(
        self, queue: cl.CommandQueue, *, wait_for: Sequence[cl.Event] | None = None,
        checking_once: Sequence[str] = (), auto_events: bool = True, **kw: Any,
    ) -> cl.Event:
        """Launch the 2D outer-product main tile and optional harmonic tail."""
        base = {
            "n_src": int(kw["src_l2"].shape[1]), "n_tgt": int(kw["u_H"].shape[1]),
            **kw,
        }
        evt = self.outer_sched.launch(
            queue, wait_for=wait_for, checking_once=checking_once,
            auto_events=(self.h_rem == 0) and auto_events, n_gh=self.n_gh, **base,
        )
        if self.h_rem > 0 and self.tail_sched is not None:
            evt = self.tail_sched.launch(
                queue, wait_for=[evt], checking_once=checking_once,
                auto_events=auto_events, n_h=self.h_rem,
                t_h_offset=self.h_main, u_h_offset=self.h_main, **base,
            )
        return evt


class _SVDTwoStageRunner:
    """Two-stage low-rank List 1 launcher for ``loopty.stream_batches``."""

    def __init__(
        self, proj_sched: Schedule, recon_sched: Schedule, tile_b: int, *,
        proj_outer_sched: Schedule | None = None,
        proj_tail_sched: Schedule | None = None, proj_bn: int = 0,
        recon_outer_sched: Schedule | None = None,
        recon_tail_sched: Schedule | None = None, recon_bn: int = 0,
    ) -> None:
        self.proj_sched, self.recon_sched, self.tile_b = (
            proj_sched, recon_sched, int(tile_b)
        )
        self.proj_outer_sched, self.proj_tail_sched, self.proj_bn = (
            proj_outer_sched, proj_tail_sched, int(proj_bn)
        )
        self.recon_outer_sched, self.recon_tail_sched, self.recon_bn = (
            recon_outer_sched, recon_tail_sched, int(recon_bn)
        )

    def launch(
        self, queue: cl.CommandQueue, *, wait_for: Sequence[cl.Event] | None = None,
        checking_once: Sequence[str] = (), auto_events: bool = True,
        src_l2: pyopencl.array.Array, U_case: pyopencl.array.Array,
        V_case: pyopencl.array.Array, sbox_idx: pyopencl.array.Array,
        scale: pyopencl.array.Array, tbox_idx: pyopencl.array.Array,
        u_H: pyopencl.array.Array, tmp_buf: pyopencl.array.Array,
    ) -> cl.Event:
        """Launch SVD stage-1 projection and stage-2 reconstruction on *queue*."""
        n_g, rk, n_t = (
            int(sbox_idx.shape[0]), int(U_case.shape[1]), int(u_H.shape[1])
        )
        tmp_v = tmp_buf[: n_g * self.tile_b * rk].reshape(n_g, self.tile_b, rk)
        p_ok = (
            self.proj_bn > 0 and rk >= 2 * self.proj_bn
            and (rk % self.proj_bn == 0 or (rk % self.proj_bn) * 5 <= rk)
        )
        evt1 = _launch_outer_stage(
            queue, wait_for, tuple(a for a in checking_once if a == "sbox_idx"),
            False, {
                "n_src": int(src_l2.shape[1]), "n_rank": rk, "src_l2": src_l2,
                "U_case": U_case, "sbox_idx": sbox_idx, "scale": scale, "tmp": tmp_v,
            },
            rk, self.proj_bn, self.proj_outer_sched, self.proj_tail_sched,
            self.proj_sched, use_outer=p_ok, g_key="n_gk", n_key="n_k",
            off_key="k_offset",
        )
        return _launch_outer_stage(
            queue, [evt1], tuple(a for a in checking_once if a == "tbox_idx"),
            auto_events, {
                "n_rank": rk, "n_tgt": n_t, "tmp": tmp_v,
                "V_case": V_case, "tbox_idx": tbox_idx, "u_H": u_H,
            },
            n_t, self.recon_bn, self.recon_outer_sched, self.recon_tail_sched,
            self.recon_sched, use_outer=(self.recon_bn > 0 and n_t >= self.recon_bn),
            g_key="n_gh", n_key="n_h", off_key="h_offset",
        )


def _tiled_step_kwargs(
    steps: Sequence[PDEList1StreamStep], shape: tuple[int, ...],
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return [
        {
            "tbox_idx": s.tiled_tbox_idx_dev.reshape(*shape),
            "sbox_idx": s.tiled_sbox_idx_dev.reshape(*shape),
            "scale": s.tiled_scale_dev.reshape(*shape),
            **(extra or {}),
        }
        for s in steps
        if s.tiled_tbox_idx_dev is not None and s.tiled_sbox_idx_dev is not None
        and s.tiled_scale_dev is not None
    ]


def run_svd_list1_steps(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array,
    svd_factors: PDEList1SVDFactors, stream_plan: PDEList1StreamPlan,
    steps: Sequence[PDEList1StreamStep], u_H_dev: pyopencl.array.Array, *,
    transform: str = "auto", slots: int = 2, allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Accumulate low-rank SVD List 1 *steps* into ``u_H_dev``."""
    cl, cla = _require_pyopencl()
    active = tuple(s for s in steps if int(svd_factors.ranks.get(s.case_id, 0)) > 0)
    if not active or u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev)
    val_dt, n_t = np.dtype(u_H_dev.dtype), int(u_H_dev.shape[1])
    kind, _ = resolve_transform_kind(queue, transform)
    use_tiled = (
        stream_plan.tile_b > 1
        and all(s.tiled_tbox_idx_dev is not None for s in active)
        and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
    )
    svd_tb = _choose_svd_tile_b(
        queue, kind, stream_plan.tile_b, val_dt, use_tiled=use_tiled
    )
    max_rk = max(int(svd_factors.ranks[s.case_id]) for s in active)
    proj_op = recon_op = None
    if kind == "gpu" and use_tiled:
        recon_op = _choose_gpu_outer_product_params(
            queue, stream_plan.tile_b, n_t, val_dt, mode="svd_recon"
        )
        proj_op = _choose_gpu_outer_product_params(
            queue, stream_plan.tile_b, max_rk, val_dt, mode="svd_proj"
        )
        svd_tb = recon_op[0] if recon_op else (proj_op[0] if proj_op else svd_tb)
    u_h_use = u_H_dev if svd_tb > 1 else u_H_dev[: stream_plan.n_tboxes]
    max_rows = max(
        int(s.tiled_tbox_idx_dev.size)
        if (svd_tb > 1 and s.tiled_tbox_idx_dev is not None) else int(s.n_pairs)
        for s in active
    )
    tmp_buf = cla.empty(
        queue, (max_rows * max_rk,), dtype=val_dt, allocator=allocator
    )
    p_wg = 1 if kind == "cpu" else _choose_gpu_tiled_list1_wg(queue, max_rk)
    r_wg = 1 if kind == "cpu" else _choose_gpu_tiled_list1_wg(queue, n_t)
    proj_os = proj_ts = recon_os = recon_ts = None
    proj_bn = recon_bn = 0
    if (
        kind == "gpu" and svd_tb > 1
        and val_dt in (np.dtype(np.float64), np.dtype(np.complex128))
        and svd_tb * 2 * val_dt.itemsize <= _OUTER_ACC_BUDGET_BYTES
        and (proj_op is not None or recon_op is not None)
    ):
        op_th, op_wg = (proj_op[1], proj_op[2]) if proj_op is not None else (2, 32)
        bn_p = op_th * op_wg
        if proj_op is not None or any(
            (r := int(svd_factors.ranks[s.case_id])) >= 2 * bn_p
            and (r % bn_p == 0 or (r % bn_p) * 5 <= r) for s in active
        ):
            proj_os = _sc.pde_list1_svd_project_outer_gpu_schedule(
                svd_tb, op_th, op_wg, val_dtype=val_dt
            )
            proj_ts = _sc.pde_list1_svd_project_tail_gpu_schedule(
                svd_tb, _choose_gpu_tiled_list1_wg(queue, bn_p), val_dtype=val_dt
            )
            proj_bn = bn_p
        if recon_op is not None:
            _, r_th, r_wg_o = recon_op
            recon_bn = r_th * r_wg_o
            recon_os = _sc.pde_list1_svd_reconstruct_outer_gpu_schedule(
                svd_tb, r_th, r_wg_o, val_dtype=val_dt
            )
            if (r_rem := n_t % recon_bn) > 0:
                recon_ts = _sc.pde_list1_svd_reconstruct_tail_gpu_schedule(
                    svd_tb, _choose_gpu_tiled_list1_wg(queue, r_rem),
                    val_dtype=val_dt,
                )
    runner = _SVDTwoStageRunner(
        _sc.pde_list1_svd_project_schedule(kind, svd_tb, p_wg, val_dtype=val_dt),
        _sc.pde_list1_svd_reconstruct_schedule(kind, svd_tb, r_wg, val_dtype=val_dt),
        svd_tb, proj_outer_sched=proj_os, proj_tail_sched=proj_ts, proj_bn=proj_bn,
        recon_outer_sched=recon_os, recon_tail_sched=recon_ts, recon_bn=recon_bn,
    )
    step_kw = _tiled_step_kwargs(active, (-1, svd_tb)) if svd_tb > 1 else [
        {
            "tbox_idx": s.tbox_idx_dev.reshape(s.n_pairs, 1),
            "sbox_idx": s.sbox_idx_dev.reshape(s.n_pairs, 1),
            "scale": s.scale_dev.reshape(s.n_pairs, 1),
        }
        for s in active
    ]
    if svd_factors.factors_dev is not None:
        cur_w, evt, last = wait_for, None, len(active) - 1
        for i, (st, skw) in enumerate(zip(active, step_kw, strict=True)):
            u_d, v_d = svd_factors.factors_dev[st.case_id]
            evt = runner.launch(
                queue, wait_for=cur_w, checking_once=("sbox_idx", "tbox_idx"),
                auto_events=(i == last), src_l2=src_l2_dev, U_case=u_d, V_case=v_d,
                u_H=u_h_use, tmp_buf=tmp_buf, **skw,
            )
            cur_w = [evt]
    else:
        assert svd_factors.factors_host is not None
        evt = stream_batches(
            runner, queue,
            [
                {
                    "U_case": svd_factors.factors_host[s.case_id][0],
                    "V_case": svd_factors.factors_host[s.case_id][1],
                }
                for s in active
            ],
            fixed_kwargs={"src_l2": src_l2_dev, "u_H": u_h_use, "tmp_buf": tmp_buf},
            step_kwargs=step_kw, checking_once=("sbox_idx", "tbox_idx"),
            wait_for=wait_for, slots=slots,
            pinned=bool(queue.device.type & cl.device_type.GPU),
        )
    assert evt is not None
    tmp_buf.add_event(evt)
    u_H_dev.add_event(evt)
    return evt


def _run_case_grouped_list1(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array,
    stream_plan: PDEList1StreamPlan, u_H_dev: pyopencl.array.Array,
    dispatch_dense: Callable[..., cl.Event], *,
    resident_tail_offset: bool, svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0, transform: str = "auto", slots: int = 2,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
    allow_gemm: bool = True, allow_outer: bool = True, gemm_only: bool = False,
    allocator: Any = None, wait_for: Sequence[cl.Event] | None = None,
    extra_noop_arrays: tuple[Any, ...] = (),
) -> cl.Event:
    cl, _ = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(
            queue, u_H_dev, wait_for, src_l2_dev,
            box_disp_mass_dev, *extra_noop_arrays,
        )
    evt = _zero_device_buffer(queue, u_H_dev, wait_for, transform=transform)
    if not stream_plan.steps:
        return evt
    svd_ranks = svd_factors.ranks if svd_factors is not None else {}
    dense_steps = tuple(s for s in stream_plan.steps if s.case_id not in svd_ranks)
    svd_steps = tuple(s for s in stream_plan.steps if s.case_id in svd_ranks)
    val_dt = np.dtype(u_H_dev.dtype)
    n_src_v, n_tgt_v = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])
    kind, wg = resolve_transform_kind(queue, transform)

    if dense_steps:
        fixed_kw = {"src_l2": src_l2_dev, "u_H": u_H_dev}
        fixed_s = {"n_src": n_src_v, "n_tgt": n_tgt_v, **fixed_kw}
        use_tiled = (
            kind == "gpu" and stream_plan.tile_b > 1
            and all(s.tiled_tbox_idx_dev is not None for s in dense_steps)
            and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
        )
        launched = False

        def _try(fn: Callable[[], cl.Event], *, strict: bool = False) -> bool:
            nonlocal evt
            try:
                evt = fn()
                return True
            except cl.LogicError as exc:
                if strict or not _is_wg_error(exc):
                    raise
            except FaultyCompilerError:
                if strict:
                    raise
            return False

        if gemm_only or (
            allow_gemm and use_tiled and _should_use_streamed_gemm(
                n_src_v, n_tgt_v, val_dt, force_gemm=force_gemm,
                gemm_threshold_bytes=gemm_threshold_bytes,
            )
        ):
            gp = _choose_gpu_gemm_list1_params(
                queue, n_src_v, n_tgt_v, val_dt, allow_small_gpu=bool(force_gemm)
            )
            compat = (
                gp is not None and stream_plan.tile_b == gp[0] * gp[1]
                and int(u_H_dev.shape[0])
                >= stream_plan.n_tboxes + stream_plan.pad_rows
            )
            if gemm_only and not compat:
                raise ValueError(
                    "run_resident_case_list1_gpu requires a GEMM-compatible "
                    "stream_plan and padded u_H_dev"
                )
            if compat:
                assert gp is not None
                rm, wm, rn, wn, bk = gp
                bn = rn * wn
                n_gh_v, n_gk_v, n_krem_v = (
                    n_tgt_v // bn, n_src_v // bk, n_src_v % bk
                )
                s_gemm = _sc.pde_stream_case_list1_gemm_schedule(
                    rm, wm, rn, wn, bk, val_dtype=val_dt
                )
                skw_g = _tiled_step_kwargs(
                    dense_steps, (-1, rm, wm),
                    {"n_gh": n_gh_v, "n_gk": n_gk_v, "n_krem": n_krem_v},
                )
                def _run_gemm() -> cl.Event:
                    ev = (
                        dispatch_dense(
                            s_gemm, dense_steps, skw_g, fixed_s, evt, None
                        )
                        if n_gh_v > 0 else evt
                    )
                    h_main, n_hrem = n_gh_v * bn, n_tgt_v - n_gh_v * bn
                    if n_hrem > 0:
                        ttb = (
                            8 if stream_plan.tile_b % 8 == 0 else stream_plan.tile_b
                        )
                        t_off = h_main if resident_tail_offset else 0
                        ev = dispatch_dense(
                            _sc.pde_stream_case_list1_tiled_schedule(
                                ttb, _choose_gpu_tiled_list1_wg(queue, n_hrem),
                                val_dtype=val_dt,
                            ),
                            dense_steps,
                            _tiled_step_kwargs(
                                dense_steps, (-1, ttb),
                                {
                                    "n_h": n_hrem,
                                    "t_h_offset": t_off,
                                    "u_h_offset": h_main,
                                },
                            ),
                            fixed_s, ev, None if resident_tail_offset else h_main,
                        )
                    return ev

                launched = _try(_run_gemm, strict=gemm_only)

        if (
            allow_outer and use_tiled and not launched
            and (op := _choose_gpu_outer_product_params(
                queue, stream_plan.tile_b, n_tgt_v, val_dt, mode="stream"
            )) is not None
        ):
                op_tb, op_th, op_wg = op
                n_gh_o, h_rem_o = divmod(n_tgt_v, op_th * op_wg)
                t_s = (
                    _sc.pde_stream_case_list1_tiled_schedule(
                        op_tb, _choose_gpu_tiled_list1_wg(queue, h_rem_o),
                        val_dtype=val_dt,
                    ) if h_rem_o > 0 else None
                )
                ro = _StreamOuterRunner(
                    _sc.pde_stream_case_list1_outer_gpu_schedule(
                        op_tb, op_th, op_wg, val_dtype=val_dt
                    ),
                    t_s, n_gh_o, n_gh_o * op_th * op_wg, h_rem_o,
                )
                launched = _try(lambda: dispatch_dense(
                    ro, dense_steps, _tiled_step_kwargs(dense_steps, (-1, op_tb)),
                    fixed_kw, evt, None,
                ))

        if use_tiled and not launched:
            tb_t = _choose_svd_tile_b(
                queue, "gpu", stream_plan.tile_b, val_dt, use_tiled=True
            )
            s_tiled = _sc.pde_stream_case_list1_tiled_schedule(
                tb_t, _choose_gpu_tiled_list1_wg(queue, n_tgt_v), val_dtype=val_dt
            )
            launched = _try(lambda: dispatch_dense(
                s_tiled, dense_steps, _tiled_step_kwargs(dense_steps, (-1,)),
                fixed_s, evt, None,
            ))

        if not launched:
            s_flat = specialize_schedule(
                _sc.pde_stream_case_list1_schedule("cpu") if kind == "cpu"
                else _sc.pde_stream_case_list1_schedule(
                    "gpu", *choose_gpu_2d_wg(
                        queue, wg, n_tgt_v, max(s.n_pairs for s in dense_steps)
                    )
                ),
                ("T_val", val_dt),
            )
            evt = dispatch_dense(
                s_flat, dense_steps,
                [
                    {
                        "tbox_idx": s.tbox_idx_dev, "sbox_idx": s.sbox_idx_dev,
                        "scale": s.scale_dev,
                    }
                    for s in dense_steps
                ],
                {**fixed_s, "u_H": u_H_dev[: stream_plan.n_tboxes]}, evt, None,
            )

    if svd_steps:
        assert svd_factors is not None
        evt = run_svd_list1_steps(
            queue, src_l2_dev, svd_factors, stream_plan, svd_steps, u_H_dev,
            transform=transform, slots=slots, allocator=allocator, wait_for=[evt],
        )
    return _maybe_add_disp_mass(
        queue, u_H_dev, stream_plan.n_tboxes, box_disp_mass_dev,
        csr_starts_dev, pair_sbox_dev, n_pairs, transform, evt,
    )


def _make_resident_dispatcher(
    queue: cl.CommandQueue,
    T_cases_T_dev: pyopencl.array.Array | Mapping[int, pyopencl.array.Array] | None,
) -> Callable[..., cl.Event]:
    def _dispatch(
        sched: Any, steps: Sequence[PDEList1StreamStep],
        step_kw: list[dict[str, Any]], fixed_kw: dict[str, Any],
        evt: cl.Event, _h: int | None,
    ) -> cl.Event:
        assert T_cases_T_dev is not None
        for step, skw in zip(steps, step_kw, strict=True):
            evt = sched.launch(
                queue, wait_for=[evt], checking_once=("tbox_idx", "sbox_idx"),
                auto_events=True, T_case=T_cases_T_dev[step.case_id],
                **fixed_kw, **skw,
            )
        return evt
    return _dispatch


def run_streamed_list1(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array,
    T_cases_T_host: np.ndarray | Mapping[int, np.ndarray] | None,
    stream_plan: PDEList1StreamPlan, u_H_dev: pyopencl.array.Array, *,
    slots: int = 2, **kw: Any,
) -> cl.Event:
    """Execute double-buffered host-streamed compressed List 1."""
    cl, _ = _require_pyopencl()
    use_pinned = bool(queue.device.type & cl.device_type.GPU)

    def _dispatch(
        sched: Any, steps: Sequence[PDEList1StreamStep],
        step_kw: list[dict[str, Any]], fixed_kw: dict[str, Any],
        evt: cl.Event, h_start: int | None,
    ) -> cl.Event:
        assert T_cases_T_host is not None
        return stream_batches(
            sched, queue,
            [
                {
                    "T_case": (
                        T_cases_T_host[s.case_id] if h_start is None
                        else np.ascontiguousarray(
                            T_cases_T_host[s.case_id][:, h_start:]
                        )
                    )
                }
                for s in steps
            ],
            fixed_kwargs=fixed_kw, step_kwargs=step_kw,
            checking_once=("tbox_idx", "sbox_idx"), wait_for=[evt],
            slots=slots, pinned=use_pinned,
        )

    return _run_case_grouped_list1(
        queue, src_l2_dev, stream_plan, u_H_dev, _dispatch,
        resident_tail_offset=False, slots=slots, **kw,
    )


def run_resident_case_list1_gpu(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array, stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array, **kw: Any,
) -> cl.Event:
    """Execute resident device-table case-grouped List 1 via 2D ``__local`` GEMM."""
    return _run_case_grouped_list1(
        queue, src_l2_dev, stream_plan, u_H_dev,
        _make_resident_dispatcher(queue, T_cases_T_dev),
        resident_tail_offset=True, transform="gpu", gemm_only=True,
        extra_noop_arrays=(T_cases_T_dev,), **kw,
    )


def run_resident_hybrid_list1(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array | Mapping[int, pyopencl.array.Array] | None,
    stream_plan: PDEList1StreamPlan, u_H_dev: pyopencl.array.Array, **kw: Any,
) -> cl.Event:
    """Execute resident device-table hybrid (dense + low-rank SVD) List 1."""
    return _run_case_grouped_list1(
        queue, src_l2_dev, stream_plan, u_H_dev,
        _make_resident_dispatcher(queue, T_cases_T_dev),
        resident_tail_offset=True, **kw,
    )


def run_fp16_case_list1(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array,
    fp16_bits_cases: Mapping[int, pyopencl.array.Array | np.ndarray],
    fp16_scales_cases: Mapping[int, pyopencl.array.Array | np.ndarray],
    stream_plan: PDEList1StreamPlan, u_H_dev: pyopencl.array.Array, *,
    transform: str = "auto", allocator: Any = None, **kw: Any,
) -> cl.Event:
    """Execute List 1 from per-column rescaled binary16 ``uint16`` case tables."""
    _, cla = _require_pyopencl()
    n_src_v, n_tgt_v = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])

    def _to_dev(a: Any) -> Any:
        return (
            a if isinstance(a, cla.Array)
            else cla.to_device(queue, np.ascontiguousarray(a))
        )

    def _dispatch(
        sched: Any, steps: Sequence[PDEList1StreamStep],
        step_kw: list[dict[str, Any]], fixed_kw: dict[str, Any],
        evt: cl.Event, _h: int | None,
    ) -> cl.Event:
        t_f32 = cla.empty(
            queue, (n_src_v, n_tgt_v), dtype=np.float32, allocator=allocator
        )
        unpack = select_2d_schedule(
            _sc.pde_unpack_fp16_col_scaled_schedule,
            queue, transform, n_tgt_v, n_src_v,
        )
        last_cid: int | None = None
        for step, skw in zip(steps, step_kw, strict=True):
            if step.case_id != last_cid:
                evt = unpack.launch(
                    queue, wait_for=[evt], auto_events=True,
                    in_bits=_to_dev(fp16_bits_cases[step.case_id]),
                    col_scales=_to_dev(fp16_scales_cases[step.case_id]), out=t_f32,
                )
                last_cid = step.case_id
            evt = sched.launch(
                queue, wait_for=[evt], checking_once=("tbox_idx", "sbox_idx"),
                auto_events=True, T_case=t_f32, **fixed_kw, **skw,
            )
        return evt

    return _run_case_grouped_list1(
        queue, src_l2_dev, stream_plan, u_H_dev, _dispatch,
        resident_tail_offset=True, transform=transform,
        allow_gemm=False, allow_outer=False, allocator=allocator, **kw,
    )


def run_case_list1_batch(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array | Mapping[int, pyopencl.array.Array] | None,
    T_cases_T_host: np.ndarray | Mapping[int, np.ndarray] | None,
    stream_plan: PDEList1StreamPlan, u_H_dev: pyopencl.array.Array, *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0, transform: str = "auto", allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute batched multi-RHS dense case-grouped List 1."""
    _, cla = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev, box_disp_mass_dev)
    val_dt, n_rhs_v, n_tb = (
        np.dtype(u_H_dev.dtype), int(src_l2_dev.shape[1]), stream_plan.n_tboxes
    )
    u_out = u_H_dev[:n_tb]
    evt = _zero_device_buffer(queue, u_out, wait_for, transform=transform)
    kind, wg = resolve_transform_kind(queue, transform)
    tk_main = _choose_pde_batch_tile_k(n_rhs_v, kind, val_dt)
    wg_h = min(64, max(1, int(wg))) if kind == "gpu" else 1
    for step in stream_plan.steps:
        cid, uploaded = step.case_id, False
        if T_cases_T_dev is not None and (
            isinstance(T_cases_T_dev, cla.Array)
            or (isinstance(T_cases_T_dev, Mapping) and cid in T_cases_T_dev)
        ):
            t_case_d = T_cases_T_dev[cid]
        else:
            assert T_cases_T_host is not None
            t_case_d = cla.to_device(
                queue, np.ascontiguousarray(T_cases_T_host[cid], dtype=val_dt),
                allocator=allocator,
            )
            uploaded = True
        evt = _launch_pde_tiled_k(
            queue, n_rhs_v, tk_main,
            lambda tk: _sc.pde_stream_case_list1_batch_tiled_schedule(
                kind, tk, wg_h, val_dtype=val_dt
            ),
            [evt], ("tbox_idx", "sbox_idx"),
            {
                "n_rhs": n_rhs_v, "n_src": int(src_l2_dev.shape[2]),
                "n_tgt": int(u_out.shape[2]), "src_l2": src_l2_dev,
                "T_case": t_case_d, "tbox_idx": step.tbox_idx_dev,
                "sbox_idx": step.sbox_idx_dev, "scale": step.scale_dev, "u_H": u_out,
            },
        )
        u_out.add_event(evt)
        if uploaded:
            t_case_d.add_event(evt)
    return _maybe_add_disp_mass_batch(
        queue, u_H_dev, n_tb, box_disp_mass_dev, csr_starts_dev, pair_sbox_dev,
        n_pairs, transform, evt,
    )
