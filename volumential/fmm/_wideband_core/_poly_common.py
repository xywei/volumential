# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Shared dim-generic polyhedral Loopty ``@kernel``s and schedule builders."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from loopty import Arr, Const, DType, Fin, Ragged, Schedule, dims, kernel, let

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


_n_par_sh, _n_slots_sh, _n_dir_sh = dims("n_par_sh n_slots_sh n_dir_sh")
_r_m2m_sh = Ragged("r_m2m_sh")
_T_c_sh = DType("T_c_sh")


@kernel
def m2m_shift_accum_kernel(
    child_slot: Arr[Fin[_n_par_sh], _r_m2m_sh, Fin[_n_slots_sh]],
    child_quad: Arr[Fin[_n_par_sh], _r_m2m_sh, Fin[n_ch_shift]],  # noqa: F821
    shift_up: Arr[Fin[n_ch_shift], Fin[_n_dir_sh], _T_c_sh],  # noqa: F821
    child_sig: Arr[Fin[_n_slots_sh], Fin[_n_dir_sh], _T_c_sh],
    parent_sig: Arr[Fin[_n_par_sh], Fin[_n_dir_sh], _T_c_sh],
    *,
    n_ch_shift: Const[int] = 4,
):
    """Shift-multiply child signatures and accumulate into parent signatures."""
    for p_idx in parent_sig.dom:
        for e in child_slot.dom[p_idx]:
            sl = let(child_slot[p_idx, e])
            q = let(child_quad[p_idx, e])
            for j in parent_sig.dom[0]:
                parent_sig[p_idx, j] += child_sig[sl, j] * shift_up[q, j]


@kernel
def l2l_shift_mul_kernel(
    pair_par: Arr[Fin[_n_slots_sh], Fin[_n_par_sh]],
    pair_quad: Arr[Fin[_n_slots_sh], Fin[n_ch_shift]],  # noqa: F821
    shift_dn: Arr[Fin[n_ch_shift], Fin[_n_dir_sh], _T_c_sh],  # noqa: F821
    parent_sig: Arr[Fin[_n_par_sh], Fin[_n_dir_sh], _T_c_sh],
    shifted: Arr[Fin[_n_slots_sh], Fin[_n_dir_sh], _T_c_sh],
    *,
    n_ch_shift: Const[int] = 4,
):
    """Multiply parent signatures by child downward Rokhlin shift factors."""
    for e in shifted.dom:
        p_idx = let(pair_par[e])
        q = let(pair_quad[e])
        for j in shifted.dom[0]:
            shifted[e, j] = parent_sig[p_idx, j] * shift_dn[q, j]


def apply_wideband_c_schedule(
    sched: Schedule, outer_loop: str, *, split_complex: bool, parallel: bool
) -> Schedule:
    """Apply checked CPU schedule (``split_complex`` + outer parallelism)."""
    if split_complex:
        sched = sched.split_complex()
    if parallel:
        sched = sched.parallel(sched.loop(outer_loop))
    return sched.with_host_isa()


def build_wideband_schedule(
    kern: Any, outer_loop: str, *, split_complex: bool, target: str = "c",
    parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target (``c``/``opencl``/``wasm``) ``Schedule``."""
    sched = Schedule(kern, target=target)
    if target == "c":
        return apply_wideband_c_schedule(
            sched, outer_loop, split_complex=split_complex, parallel=parallel
        )
    if split_complex:
        sched = sched.split_complex()
    if target == "opencl":
        return sched.on_groups(sched.loop(outer_loop), axis=0)
    return sched


def compile_wideband_c_kernel(
    kern: Any, outer_loop: str, *, split_complex: bool, parallel: bool = True,
    schedule_fn: Callable[[Schedule], Schedule] | None = None,
) -> NativeCKernel:
    """Compile and wrap one polyhedral wideband Native-C Loopty kernel."""
    fn = schedule_fn or (
        lambda s: apply_wideband_c_schedule(
            s, outer_loop, split_complex=split_complex, parallel=parallel
        )
    )
    return compile_native_c_kernel(kern, fn).auto_checking_once()
