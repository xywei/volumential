# SPDX-License-Identifier: MIT
# ruff: noqa: N803
"""Case-grouped, streamed, SVD, and FP16 single-RHS List 1 OpenCL runners."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Schedule, stream_batches
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime.device import (
    choose_gpu_2d_wg,
    resolve_transform_kind,
)
from volumential._runtime.schedule import select_2d_schedule, specialize_schedule
from volumential.fmm.pde_conforming.kernels._plans import (
    _OUTER_ACC_BUDGET_BYTES,
    _STREAM_GEMM_L2_THRESHOLD_BYTES,
    PDEList1StreamPlan,
    PDEList1StreamStep,
    PDEList1SVDFactors,
    _choose_gpu_gemm_list1_params,
    _choose_gpu_outer_product_params as _default_choose_gpu_outer_product_params,
    _choose_gpu_tiled_list1_wg,
    _choose_svd_tile_b,
    _is_wg_error,
    _noop_marker,
    _require_pyopencl,
    _should_use_streamed_gemm,
)
from volumential.fmm.pde_conforming.kernels._runners import (
    _maybe_add_disp_mass,
    _zero_device_buffer,
)
from volumential.fmm.pde_conforming.kernels._schedules import (
    pde_list1_svd_project_outer_gpu_schedule,
    pde_list1_svd_project_schedule,
    pde_list1_svd_project_tail_gpu_schedule,
    pde_list1_svd_reconstruct_outer_gpu_schedule,
    pde_list1_svd_reconstruct_schedule,
    pde_list1_svd_reconstruct_tail_gpu_schedule,
    pde_stream_case_list1_gemm_schedule,
    pde_stream_case_list1_outer_gpu_schedule,
    pde_stream_case_list1_schedule,
    pde_stream_case_list1_tiled_schedule,
    pde_unpack_fp16_col_scaled_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class _StreamOuterRunner:
    """2D outer-product + remainder-tail case launcher for ``stream_batches``."""

    def __init__(
        self,
        outer_sched: Schedule,
        tail_sched: Schedule | None = None,
        n_gh: int = 0,
        h_main: int = 0,
        h_rem: int = 0,
    ) -> None:
        self.outer_sched = outer_sched
        self.tail_sched = tail_sched
        self.n_gh, self.h_main, self.h_rem = int(n_gh), int(h_main), int(h_rem)

    def launch(
        self,
        queue: cl.CommandQueue,
        *,
        wait_for: Sequence[cl.Event] | None = None,
        checking_once: Sequence[str] = (),
        auto_events: bool = True,
        src_l2: pyopencl.array.Array,
        T_case: pyopencl.array.Array,
        tbox_idx: pyopencl.array.Array,
        sbox_idx: pyopencl.array.Array,
        scale: pyopencl.array.Array,
        u_H: pyopencl.array.Array,
    ) -> cl.Event:
        """Launch the 2D outer-product main tile and optional harmonic tail."""
        n_src_v, n_tgt_v = int(src_l2.shape[1]), int(u_H.shape[1])
        evt = self.outer_sched.launch(
            queue,
            wait_for=wait_for,
            checking_once=checking_once,
            auto_events=(self.h_rem == 0) and auto_events,
            n_src=n_src_v,
            n_tgt=n_tgt_v,
            n_gh=self.n_gh,
            src_l2=src_l2,
            T_case=T_case,
            tbox_idx=tbox_idx,
            sbox_idx=sbox_idx,
            scale=scale,
            u_H=u_H,
        )
        if self.h_rem > 0 and self.tail_sched is not None:
            evt = self.tail_sched.launch(
                queue,
                wait_for=[evt],
                checking_once=checking_once,
                auto_events=auto_events,
                n_src=n_src_v,
                n_tgt=n_tgt_v,
                n_h=self.h_rem,
                t_h_offset=self.h_main,
                u_h_offset=self.h_main,
                src_l2=src_l2,
                T_case=T_case,
                tbox_idx=tbox_idx,
                sbox_idx=sbox_idx,
                scale=scale,
                u_H=u_H,
            )
        return evt


class _SVDTwoStageRunner:
    """Two-stage low-rank List 1 launcher compatible with ``loopty.stream_batches``.
    """

    def __init__(
        self,
        proj_sched: Schedule,
        recon_sched: Schedule,
        tile_b: int,
        *,
        proj_outer_sched: Schedule | None = None,
        proj_tail_sched: Schedule | None = None,
        proj_bn: int = 0,
        recon_outer_sched: Schedule | None = None,
        recon_tail_sched: Schedule | None = None,
        recon_bn: int = 0,
    ) -> None:
        self.proj_sched, self.recon_sched, self.tile_b = (
            proj_sched,
            recon_sched,
            int(tile_b),
        )
        self.proj_outer_sched, self.proj_tail_sched, self.proj_bn = (
            proj_outer_sched,
            proj_tail_sched,
            int(proj_bn),
        )
        self.recon_outer_sched, self.recon_tail_sched, self.recon_bn = (
            recon_outer_sched,
            recon_tail_sched,
            int(recon_bn),
        )

    def launch(
        self,
        queue: cl.CommandQueue,
        *,
        wait_for: Sequence[cl.Event] | None = None,
        checking_once: Sequence[str] = (),
        auto_events: bool = True,
        src_l2: pyopencl.array.Array,
        U_case: pyopencl.array.Array,
        V_case: pyopencl.array.Array,
        sbox_idx: pyopencl.array.Array,
        scale: pyopencl.array.Array,
        tbox_idx: pyopencl.array.Array,
        u_H: pyopencl.array.Array,
        tmp_buf: pyopencl.array.Array,
    ) -> cl.Event:
        """Launch SVD stage-1 projection and stage-2 reconstruction on *queue*."""
        n_g_step, rank_step, n_tgt_step = (
            int(sbox_idx.shape[0]),
            int(U_case.shape[1]),
            int(u_H.shape[1]),
        )
        n_src_step = int(src_l2.shape[1])
        tmp_view = tmp_buf[: n_g_step * self.tile_b * rank_step].reshape(
            n_g_step, self.tile_b, rank_step
        )
        proj_check = tuple(a for a in checking_once if a == "sbox_idx")
        recon_check = tuple(a for a in checking_once if a == "tbox_idx")

        proj_base = {
            "n_src": n_src_step,
            "n_rank": rank_step,
            "src_l2": src_l2,
            "U_case": U_case,
            "sbox_idx": sbox_idx,
            "scale": scale,
            "tmp": tmp_view,
        }
        if (
            self.proj_outer_sched is not None
            and self.proj_bn > 0
            and rank_step >= 2 * self.proj_bn
            and (
                rank_step % self.proj_bn == 0
                or (rank_step % self.proj_bn) * 5 <= rank_step
            )
        ):
            n_gk = rank_step // self.proj_bn
            k_main, k_rem = n_gk * self.proj_bn, rank_step - n_gk * self.proj_bn
            evt1 = self.proj_outer_sched.launch(
                queue,
                wait_for=wait_for,
                checking_once=proj_check,
                auto_events=False,
                n_gk=n_gk,
                **proj_base,
            )
            if k_rem > 0:
                assert self.proj_tail_sched is not None
                evt1 = self.proj_tail_sched.launch(
                    queue,
                    wait_for=[evt1],
                    checking_once=proj_check,
                    auto_events=False,
                    n_k=k_rem,
                    k_offset=k_main,
                    **proj_base,
                )
        else:
            evt1 = self.proj_sched.launch(
                queue,
                wait_for=wait_for,
                checking_once=proj_check,
                auto_events=False,
                **proj_base,
            )

        recon_base = {
            "n_rank": rank_step,
            "n_tgt": n_tgt_step,
            "tmp": tmp_view,
            "V_case": V_case,
            "tbox_idx": tbox_idx,
            "u_H": u_H,
        }
        if (
            self.recon_outer_sched is not None
            and self.recon_bn > 0
            and n_tgt_step >= self.recon_bn
        ):
            n_gh = n_tgt_step // self.recon_bn
            h_main, h_rem = n_gh * self.recon_bn, n_tgt_step - n_gh * self.recon_bn
            evt2 = self.recon_outer_sched.launch(
                queue,
                wait_for=[evt1],
                checking_once=recon_check,
                auto_events=(auto_events and h_rem == 0),
                n_gh=n_gh,
                **recon_base,
            )
            if h_rem > 0:
                assert self.recon_tail_sched is not None
                evt2 = self.recon_tail_sched.launch(
                    queue,
                    wait_for=[evt2],
                    checking_once=recon_check,
                    auto_events=auto_events,
                    n_h=h_rem,
                    h_offset=h_main,
                    **recon_base,
                )
            return evt2

        return self.recon_sched.launch(
            queue,
            wait_for=[evt1],
            checking_once=recon_check,
            auto_events=auto_events,
            **recon_base,
        )


def _choose_gpu_outer_product_params(*args: Any, **kwargs: Any) -> Any:
    """Resolve ``_choose_gpu_outer_product_params`` through the package facade so
    monkeypatches on ``volumential.fmm.pde_conforming.kernels`` take effect.
    """
    facade = sys.modules.get("volumential.fmm.pde_conforming.kernels")
    fn = getattr(
        facade,
        "_choose_gpu_outer_product_params",
        _default_choose_gpu_outer_product_params,
    )
    return fn(*args, **kwargs)


def _tiled_step_kwargs(
    steps: Sequence[PDEList1StreamStep],
    shape: tuple[int, ...],
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build per-step reshaped ``tbox_idx``/``sbox_idx``/``scale`` launch kwargs."""
    out: list[dict[str, Any]] = []
    for step in steps:
        assert step.tiled_tbox_idx_dev is not None
        assert step.tiled_sbox_idx_dev is not None
        assert step.tiled_scale_dev is not None
        kw: dict[str, Any] = {
            "tbox_idx": step.tiled_tbox_idx_dev.reshape(*shape),
            "sbox_idx": step.tiled_sbox_idx_dev.reshape(*shape),
            "scale": step.tiled_scale_dev.reshape(*shape),
        }
        if extra:
            kw.update(extra)
        out.append(kw)
    return out


def run_svd_list1_steps(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    svd_factors: PDEList1SVDFactors,
    stream_plan: PDEList1StreamPlan,
    steps: Sequence[PDEList1StreamStep],
    u_H_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    slots: int = 2,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Accumulate low-rank SVD List 1 *steps* into ``u_H_dev`` (resident or
    streamed).
    """
    cl, cla = _require_pyopencl()
    active_steps = tuple(
        s for s in steps if int(svd_factors.ranks.get(s.case_id, 0)) > 0
    )
    if not active_steps or u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev)

    val_dt = np.dtype(u_H_dev.dtype)
    n_tgt_val = int(u_H_dev.shape[1])
    kind, _ = resolve_transform_kind(queue, transform)
    use_pinned = bool(queue.device.type & cl.device_type.GPU)
    use_tiled = (
        stream_plan.tile_b > 1
        and all(s.tiled_tbox_idx_dev is not None for s in active_steps)
        and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
    )
    svd_tb = _choose_svd_tile_b(
        queue, kind, stream_plan.tile_b, val_dt, use_tiled=use_tiled
    )
    max_rank = max(int(svd_factors.ranks[s.case_id]) for s in active_steps)

    proj_outer_params = recon_outer_params = None
    if kind == "gpu" and use_tiled:
        recon_outer_params = _choose_gpu_outer_product_params(
            queue, stream_plan.tile_b, n_tgt_val, val_dt, mode="svd_recon"
        )
        proj_outer_params = _choose_gpu_outer_product_params(
            queue, stream_plan.tile_b, max_rank, val_dt, mode="svd_proj"
        )
        if recon_outer_params is not None:
            svd_tb = recon_outer_params[0]
        elif proj_outer_params is not None:
            svd_tb = proj_outer_params[0]

    u_h_use = u_H_dev if svd_tb > 1 else u_H_dev[: stream_plan.n_tboxes]
    max_rows = max(
        int(s.tiled_tbox_idx_dev.size)
        if (svd_tb > 1 and s.tiled_tbox_idx_dev is not None)
        else int(s.n_pairs)
        for s in active_steps
    )
    tmp_buf = cla.empty(
        queue, (max_rows * max_rank,), dtype=val_dt, allocator=allocator
    )

    proj_outer_sched = proj_tail_sched = recon_outer_sched = recon_tail_sched = None
    proj_bn = recon_bn = 0
    if kind == "cpu":
        proj_sched = pde_list1_svd_project_schedule("cpu", svd_tb, val_dtype=val_dt)
        recon_sched = pde_list1_svd_reconstruct_schedule(
            "cpu", svd_tb, val_dtype=val_dt
        )
    else:
        wg_proj = _choose_gpu_tiled_list1_wg(queue, max_rank)
        wg_recon = _choose_gpu_tiled_list1_wg(queue, n_tgt_val)
        proj_sched = pde_list1_svd_project_schedule(
            "gpu", svd_tb, wg_proj, val_dtype=val_dt
        )
        recon_sched = pde_list1_svd_reconstruct_schedule(
            "gpu", svd_tb, wg_recon, val_dtype=val_dt
        )
        if (
            svd_tb > 1
            and val_dt in (np.dtype(np.float64), np.dtype(np.complex128))
            and svd_tb * 2 * val_dt.itemsize <= _OUTER_ACC_BUDGET_BYTES
            and (proj_outer_params is not None or recon_outer_params is not None)
        ):
            if proj_outer_params is not None:
                _, op_th, op_wg = proj_outer_params
            else:
                op_th, op_wg = 2, 32
            if proj_outer_params is not None or any(
                (r := int(svd_factors.ranks[s.case_id])) >= 2 * op_th * op_wg
                and (r % (op_th * op_wg) == 0 or (r % (op_th * op_wg)) * 5 <= r)
                for s in active_steps
            ):
                proj_outer_sched = pde_list1_svd_project_outer_gpu_schedule(
                    svd_tb, op_th, op_wg, val_dtype=val_dt
                )
                proj_tail_sched = pde_list1_svd_project_tail_gpu_schedule(
                    svd_tb,
                    _choose_gpu_tiled_list1_wg(queue, op_th * op_wg),
                    val_dtype=val_dt,
                )
                proj_bn = op_th * op_wg
            if recon_outer_params is not None:
                _, r_th, r_wg = recon_outer_params
                recon_outer_sched = pde_list1_svd_reconstruct_outer_gpu_schedule(
                    svd_tb, r_th, r_wg, val_dtype=val_dt
                )
                r_rem = n_tgt_val % (r_th * r_wg)
                if r_rem > 0:
                    recon_tail_sched = pde_list1_svd_reconstruct_tail_gpu_schedule(
                        svd_tb,
                        _choose_gpu_tiled_list1_wg(queue, r_rem),
                        val_dtype=val_dt,
                    )
                recon_bn = r_th * r_wg

    runner = _SVDTwoStageRunner(
        proj_sched,
        recon_sched,
        svd_tb,
        proj_outer_sched=proj_outer_sched,
        proj_tail_sched=proj_tail_sched,
        proj_bn=proj_bn,
        recon_outer_sched=recon_outer_sched,
        recon_tail_sched=recon_tail_sched,
        recon_bn=recon_bn,
    )
    step_kw = (
        _tiled_step_kwargs(active_steps, (-1, svd_tb))
        if svd_tb > 1
        else [
            {
                "tbox_idx": s.tbox_idx_dev.reshape(s.n_pairs, 1),
                "sbox_idx": s.sbox_idx_dev.reshape(s.n_pairs, 1),
                "scale": s.scale_dev.reshape(s.n_pairs, 1),
            }
            for s in active_steps
        ]
    )

    if svd_factors.factors_dev is not None:
        cur_wait: Sequence[cl.Event] | None = wait_for
        evt: cl.Event | None = None
        last_idx = len(active_steps) - 1
        for i, (step, skw) in enumerate(zip(active_steps, step_kw, strict=True)):
            u_dev, v_dev = svd_factors.factors_dev[step.case_id]
            evt = runner.launch(
                queue,
                wait_for=cur_wait,
                checking_once=("sbox_idx", "tbox_idx"),
                auto_events=(i == last_idx),
                src_l2=src_l2_dev,
                U_case=u_dev,
                V_case=v_dev,
                u_H=u_h_use,
                tmp_buf=tmp_buf,
                **skw,
            )
            cur_wait = [evt]
        assert evt is not None
    else:
        assert svd_factors.factors_host is not None
        batches = [
            {
                "U_case": svd_factors.factors_host[s.case_id][0],
                "V_case": svd_factors.factors_host[s.case_id][1],
            }
            for s in active_steps
        ]
        evt = stream_batches(
            runner,
            queue,
            batches,
            fixed_kwargs={"src_l2": src_l2_dev, "u_H": u_h_use, "tmp_buf": tmp_buf},
            step_kwargs=step_kw,
            checking_once=("sbox_idx", "tbox_idx"),
            wait_for=wait_for,
            slots=slots,
            pinned=use_pinned,
        )

    tmp_buf.add_event(evt)
    u_H_dev.add_event(evt)
    del tmp_buf
    return evt


def _run_case_grouped_list1(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    dispatch_dense: Callable[
        [
            Any,
            Sequence[PDEList1StreamStep],
            list[dict[str, Any]],
            dict[str, Any],
            cl.Event,
            int | None,
        ],
        cl.Event,
    ],
    *,
    resident_tail_offset: bool,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    slots: int = 2,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
    allow_gemm: bool = True,
    allow_outer: bool = True,
    gemm_only: bool = False,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
    extra_noop_arrays: tuple[Any, ...] = (),
) -> cl.Event:
    """Shared parameterized case-grouped List 1 dispatch engine (streamed, resident,
    hybrid, fp16).
    """
    cl, _ = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(
            queue,
            u_H_dev,
            wait_for,
            src_l2_dev,
            box_disp_mass_dev,
            *extra_noop_arrays,
        )

    evt = _zero_device_buffer(queue, u_H_dev, wait_for, transform=transform)
    if not stream_plan.steps:
        return evt

    svd_ranks = svd_factors.ranks if svd_factors is not None else {}
    dense_steps = tuple(s for s in stream_plan.steps if s.case_id not in svd_ranks)
    svd_steps = tuple(s for s in stream_plan.steps if s.case_id in svd_ranks)

    val_dt = np.dtype(u_H_dev.dtype)
    n_src_val, n_tgt_val = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])
    kind, wg = resolve_transform_kind(queue, transform)

    if dense_steps:
        fixed_kw = {"src_l2": src_l2_dev, "u_H": u_H_dev}
        fixed_kw_strided = {
            "n_src": n_src_val,
            "n_tgt": n_tgt_val,
            "src_l2": src_l2_dev,
            "u_H": u_H_dev,
        }
        use_tiled_gpu = (
            kind == "gpu"
            and stream_plan.tile_b > 1
            and all(s.tiled_tbox_idx_dev is not None for s in dense_steps)
            and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
        )
        launched = False

        # Tier 1: 2D __local K-tiled GEMM (+ optional tiled column tail)
        if gemm_only or (
            allow_gemm
            and use_tiled_gpu
            and _should_use_streamed_gemm(
                n_src_val,
                n_tgt_val,
                val_dt,
                force_gemm=force_gemm,
                gemm_threshold_bytes=gemm_threshold_bytes,
            )
        ):
            gemm_params = _choose_gpu_gemm_list1_params(
                queue, n_src_val, n_tgt_val, val_dt, allow_small_gpu=bool(force_gemm)
            )
            compat = (
                gemm_params is not None
                and stream_plan.tile_b == gemm_params[0] * gemm_params[1]
                and int(u_H_dev.shape[0])
                >= stream_plan.n_tboxes + stream_plan.pad_rows
            )
            if gemm_only and not compat:
                raise ValueError(
                    "run_resident_case_list1_gpu requires a "
                    "GEMM-compatible stream_plan and padded u_H_dev"
                )
            if compat:
                assert gemm_params is not None
                rm, wm, rn, wn, bk = gemm_params
                bn = rn * wn
                n_gh_val, n_gk_val, n_krem_val = (
                    n_tgt_val // bn,
                    n_src_val // bk,
                    n_src_val % bk,
                )
                sched_gemm = pde_stream_case_list1_gemm_schedule(
                    rm, wm, rn, wn, bk, val_dtype=val_dt
                )
                step_kw_gemm = [
                    {
                        "n_gh": n_gh_val,
                        "n_gk": n_gk_val,
                        "n_krem": n_krem_val,
                        "tbox_idx": s.tiled_tbox_idx_dev.reshape(
                            int(s.tiled_tbox_idx_dev.shape[0]), rm, wm
                        ),
                        "sbox_idx": s.tiled_sbox_idx_dev.reshape(
                            int(s.tiled_sbox_idx_dev.shape[0]), rm, wm
                        ),
                        "scale": s.tiled_scale_dev.reshape(
                            int(s.tiled_scale_dev.shape[0]), rm, wm
                        ),
                    }
                    for s in dense_steps
                    if s.tiled_tbox_idx_dev is not None
                    and s.tiled_sbox_idx_dev is not None
                    and s.tiled_scale_dev is not None
                ]
                try:
                    if n_gh_val > 0:
                        evt = dispatch_dense(
                            sched_gemm,
                            dense_steps,
                            step_kw_gemm,
                            fixed_kw_strided,
                            evt,
                            None,
                        )
                    h_main = n_gh_val * bn
                    n_hrem = n_tgt_val - h_main
                    if n_hrem > 0:
                        tail_tb = (
                            8 if stream_plan.tile_b % 8 == 0 else stream_plan.tile_b
                        )
                        sched_tail = pde_stream_case_list1_tiled_schedule(
                            tail_tb,
                            _choose_gpu_tiled_list1_wg(queue, n_hrem),
                            val_dtype=val_dt,
                        )
                        step_kw_tail = _tiled_step_kwargs(
                            dense_steps,
                            (-1, tail_tb),
                            {
                                "n_h": n_hrem,
                                "t_h_offset": h_main if resident_tail_offset else 0,
                                "u_h_offset": h_main,
                            },
                        )
                        evt = dispatch_dense(
                            sched_tail,
                            dense_steps,
                            step_kw_tail,
                            fixed_kw_strided,
                            evt,
                            None if resident_tail_offset else h_main,
                        )
                    launched = True
                except cl.LogicError as exc:
                    if gemm_only or not _is_wg_error(exc):
                        raise
                except FaultyCompilerError:
                    if gemm_only:
                        raise

        # Tier 2: 2D register-blocked outer-product GPU + remainder tail
        if allow_outer and use_tiled_gpu and not launched:
            outer_params = _choose_gpu_outer_product_params(
                queue, stream_plan.tile_b, n_tgt_val, val_dt, mode="stream"
            )
            if outer_params is not None:
                op_tb, op_th, op_wg = outer_params
                op_bn = op_th * op_wg
                n_gh_op = n_tgt_val // op_bn
                h_main_op = n_gh_op * op_bn
                h_rem_op = n_tgt_val - h_main_op
                tail_sched = (
                    pde_stream_case_list1_tiled_schedule(
                        op_tb,
                        _choose_gpu_tiled_list1_wg(queue, h_rem_op),
                        val_dtype=val_dt,
                    )
                    if h_rem_op > 0
                    else None
                )
                outer_runner = _StreamOuterRunner(
                    pde_stream_case_list1_outer_gpu_schedule(
                        op_tb, op_th, op_wg, val_dtype=val_dt
                    ),
                    tail_sched,
                    n_gh_op,
                    h_main_op,
                    h_rem_op,
                )
                try:
                    evt = dispatch_dense(
                        outer_runner,
                        dense_steps,
                        _tiled_step_kwargs(dense_steps, (-1, op_tb)),
                        fixed_kw,
                        evt,
                        None,
                    )
                    launched = True
                except cl.LogicError as exc:
                    if not _is_wg_error(exc):
                        raise
                except FaultyCompilerError:
                    pass

        # Tier 3: Zero-barrier register-tiled GPU
        if use_tiled_gpu and not launched:
            tiled_tb = _choose_svd_tile_b(
                queue, "gpu", stream_plan.tile_b, val_dt, use_tiled=True
            )
            sched_tiled = pde_stream_case_list1_tiled_schedule(
                tiled_tb,
                _choose_gpu_tiled_list1_wg(queue, n_tgt_val),
                val_dtype=val_dt,
            )
            step_kw_tiled = _tiled_step_kwargs(dense_steps, (-1,))
            try:
                evt = dispatch_dense(
                    sched_tiled,
                    dense_steps,
                    step_kw_tiled,
                    fixed_kw_strided,
                    evt,
                    None,
                )
                launched = True
            except cl.LogicError as exc:
                if not _is_wg_error(exc):
                    raise

        # Tier 4: Flat per-case fallback (CPU SIMD expand_reduction or GPU 2D)
        if not launched:
            u_h_flat = u_H_dev[: stream_plan.n_tboxes]
            if kind == "cpu":
                sched_flat = specialize_schedule(
                    pde_stream_case_list1_schedule("cpu"), ("T_val", val_dt)
                )
            else:
                in_wg, out_wg = choose_gpu_2d_wg(
                    queue, wg, n_tgt_val, max(s.n_pairs for s in dense_steps)
                )
                sched_flat = specialize_schedule(
                    pde_stream_case_list1_schedule("gpu", in_wg, out_wg),
                    ("T_val", val_dt),
                )
            step_kw_flat = [
                {
                    "tbox_idx": s.tbox_idx_dev,
                    "sbox_idx": s.sbox_idx_dev,
                    "scale": s.scale_dev,
                }
                for s in dense_steps
            ]
            evt = dispatch_dense(
                sched_flat,
                dense_steps,
                step_kw_flat,
                {
                    "n_src": n_src_val,
                    "n_tgt": n_tgt_val,
                    "src_l2": src_l2_dev,
                    "u_H": u_h_flat,
                },
                evt,
                None,
            )

    if svd_steps:
        assert svd_factors is not None
        evt = run_svd_list1_steps(
            queue,
            src_l2_dev,
            svd_factors,
            stream_plan,
            svd_steps,
            u_H_dev,
            transform=transform,
            slots=slots,
            allocator=allocator,
            wait_for=[evt],
        )

    return _maybe_add_disp_mass(
        queue,
        u_H_dev,
        stream_plan.n_tboxes,
        box_disp_mass_dev,
        csr_starts_dev,
        pair_sbox_dev,
        n_pairs,
        transform,
        evt,
    )


def run_streamed_list1(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_host: np.ndarray | Mapping[int, np.ndarray] | None,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    slots: int = 2,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute double-buffered host-streamed compressed List 1 via
    ``loopty.stream_batches``.
    """
    cl, _ = _require_pyopencl()
    use_pinned = bool(queue.device.type & cl.device_type.GPU)

    def _dispatch(
        sched: Any,
        steps: Sequence[PDEList1StreamStep],
        step_kw: list[dict[str, Any]],
        fixed_kw: dict[str, Any],
        evt: cl.Event,
        host_h_start: int | None,
    ) -> cl.Event:
        assert T_cases_T_host is not None
        batches = [
            {
                "T_case": T_cases_T_host[s.case_id]
                if host_h_start is None
                else np.ascontiguousarray(
                    T_cases_T_host[s.case_id][:, host_h_start:]
                )
            }
            for s in steps
        ]
        return stream_batches(
            sched,
            queue,
            batches,
            fixed_kwargs=fixed_kw,
            step_kwargs=step_kw,
            checking_once=("tbox_idx", "sbox_idx"),
            wait_for=[evt],
            slots=slots,
            pinned=use_pinned,
        )

    return _run_case_grouped_list1(
        queue,
        src_l2_dev,
        stream_plan,
        u_H_dev,
        _dispatch,
        resident_tail_offset=False,
        svd_factors=svd_factors,
        box_disp_mass_dev=box_disp_mass_dev,
        csr_starts_dev=csr_starts_dev,
        pair_sbox_dev=pair_sbox_dev,
        n_pairs=n_pairs,
        transform=transform,
        slots=slots,
        force_gemm=force_gemm,
        gemm_threshold_bytes=gemm_threshold_bytes,
        allocator=allocator,
        wait_for=wait_for,
    )


def _make_resident_dispatcher(
    queue: cl.CommandQueue,
    T_cases_T_dev: pyopencl.array.Array | Mapping[int, pyopencl.array.Array] | None,
) -> Callable[
    [
        Any,
        Sequence[PDEList1StreamStep],
        list[dict[str, Any]],
        dict[str, Any],
        cl.Event,
        int | None,
    ],
    cl.Event,
]:
    """Return a resident device-table dispatcher callback for
    ``_run_case_grouped_list1``.
    """

    def _dispatch(
        sched: Any,
        steps: Sequence[PDEList1StreamStep],
        step_kw: list[dict[str, Any]],
        fixed_kw: dict[str, Any],
        evt: cl.Event,
        _h: int | None,
    ) -> cl.Event:
        assert T_cases_T_dev is not None
        cur_wait: Sequence[cl.Event] = [evt]
        for step, skw in zip(steps, step_kw, strict=True):
            evt = sched.launch(
                queue,
                wait_for=cur_wait,
                checking_once=("tbox_idx", "sbox_idx"),
                auto_events=True,
                T_case=T_cases_T_dev[step.case_id],
                **fixed_kw,
                **skw,
            )
            cur_wait = [evt]
        return evt

    return _dispatch


def run_resident_case_list1_gpu(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    force_gemm: bool = False,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute resident device-table case-grouped List 1 via 2D ``__local`` GEMM."""
    return _run_case_grouped_list1(
        queue,
        src_l2_dev,
        stream_plan,
        u_H_dev,
        _make_resident_dispatcher(queue, T_cases_T_dev),
        resident_tail_offset=True,
        box_disp_mass_dev=box_disp_mass_dev,
        csr_starts_dev=csr_starts_dev,
        pair_sbox_dev=pair_sbox_dev,
        n_pairs=n_pairs,
        transform="gpu",
        force_gemm=force_gemm,
        gemm_only=True,
        wait_for=wait_for,
        extra_noop_arrays=(T_cases_T_dev,),
    )


def run_resident_hybrid_list1(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array | Mapping[int, pyopencl.array.Array] | None,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute resident device-table hybrid (dense + low-rank SVD) List 1 on CPU or
    GPU.
    """
    return _run_case_grouped_list1(
        queue,
        src_l2_dev,
        stream_plan,
        u_H_dev,
        _make_resident_dispatcher(queue, T_cases_T_dev),
        resident_tail_offset=True,
        svd_factors=svd_factors,
        box_disp_mass_dev=box_disp_mass_dev,
        csr_starts_dev=csr_starts_dev,
        pair_sbox_dev=pair_sbox_dev,
        n_pairs=n_pairs,
        transform=transform,
        force_gemm=force_gemm,
        gemm_threshold_bytes=gemm_threshold_bytes,
        allocator=allocator,
        wait_for=wait_for,
    )


def run_fp16_case_list1(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    fp16_bits_cases: Mapping[int, pyopencl.array.Array | np.ndarray],
    fp16_scales_cases: Mapping[int, pyopencl.array.Array | np.ndarray],
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute List 1 from per-column rescaled IEEE-754 binary16 ``uint16`` case
    tables.
    """
    _, cla = _require_pyopencl()
    n_src_val, n_tgt_val = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])

    def _dispatch(
        sched: Any,
        steps: Sequence[PDEList1StreamStep],
        step_kw: list[dict[str, Any]],
        fixed_kw: dict[str, Any],
        evt: cl.Event,
        _h: int | None,
    ) -> cl.Event:
        t_case_f32 = cla.empty(
            queue, (n_src_val, n_tgt_val), dtype=np.float32, allocator=allocator
        )
        unpack_sched = select_2d_schedule(
            pde_unpack_fp16_col_scaled_schedule,
            queue,
            transform,
            n_tgt_val,
            n_src_val,
        )
        last_cid: int | None = None
        for step, skw in zip(steps, step_kw, strict=True):
            cid = step.case_id
            if cid != last_cid:
                b_src, s_src = fp16_bits_cases[cid], fp16_scales_cases[cid]
                b_dev = (
                    b_src
                    if isinstance(b_src, cla.Array)
                    else cla.to_device(queue, np.ascontiguousarray(b_src))
                )
                s_dev = (
                    s_src
                    if isinstance(s_src, cla.Array)
                    else cla.to_device(queue, np.ascontiguousarray(s_src))
                )
                evt = unpack_sched.launch(
                    queue,
                    wait_for=[evt],
                    auto_events=True,
                    in_bits=b_dev,
                    col_scales=s_dev,
                    out=t_case_f32,
                )
                last_cid = cid
            evt = sched.launch(
                queue,
                wait_for=[evt],
                checking_once=("tbox_idx", "sbox_idx"),
                auto_events=True,
                T_case=t_case_f32,
                **fixed_kw,
                **skw,
            )
        del t_case_f32
        return evt

    return _run_case_grouped_list1(
        queue,
        src_l2_dev,
        stream_plan,
        u_H_dev,
        _dispatch,
        resident_tail_offset=True,
        svd_factors=svd_factors,
        box_disp_mass_dev=box_disp_mass_dev,
        csr_starts_dev=csr_starts_dev,
        pair_sbox_dev=pair_sbox_dev,
        n_pairs=n_pairs,
        transform=transform,
        allow_gemm=False,
        allow_outer=False,
        allocator=allocator,
        wait_for=wait_for,
    )
