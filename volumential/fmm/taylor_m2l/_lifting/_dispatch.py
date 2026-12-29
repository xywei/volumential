# SPDX-License-Identifier: MIT
"""Device and host lifting operator bundles, dispatch hooks, and vector tables."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.native_c_backend import NativeCKernel
from volumential.fmm.taylor_m2l._lifting._kernels import (
    _lift_1ch_c_knl,
    _lift_2ch_c_knl,
    taylor_exp_lift_1ch_schedule,
    taylor_exp_lift_2ch_schedule,
)
from volumential.fmm.taylor_m2l._lifting._specs import (
    ConeLiftingSymbol,
    PlaneWaveLiftingSpec,
)
from volumential.fmm.taylor_m2l.kernels import (
    launch_1d,
    launch_2d,
    taylor_biharmonic_monopole_csr_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None


# ---------------------------------------------------------------------------
# 7. Device & Host Lifting Operator Bundles + Thin Dispatch Hooks
# ---------------------------------------------------------------------------


@dataclass
class MonomialLiftingDeviceOps:
    """Device- and host-resident per-cone symbolic lifting tables for one level."""

    spec: PlaneWaveLiftingSpec
    work_dtype: np.dtype[Any]
    global_scale: float
    cone_symbols: tuple[ConeLiftingSymbol, ...]
    monopole_const_by_cone: tuple[float, ...]
    # Device arrays indexed by cone_id in 0..2d-1
    s00_re_dev: tuple[pyopencl.array.Array, ...]
    s00_im_dev: tuple[pyopencl.array.Array, ...]
    s01_re_dev: tuple[pyopencl.array.Array | None, ...]
    s01_im_dev: tuple[pyopencl.array.Array | None, ...]
    s11_re_dev: tuple[pyopencl.array.Array | None, ...]
    s11_im_dev: tuple[pyopencl.array.Array | None, ...]
    # Contiguous host arrays in work_dtype for Native-C dispatch
    s00_re_host: tuple[np.ndarray, ...]
    s00_im_host: tuple[np.ndarray, ...]
    s01_re_host: tuple[np.ndarray | None, ...]
    s01_im_host: tuple[np.ndarray | None, ...]
    s11_re_host: tuple[np.ndarray | None, ...]
    s11_im_host: tuple[np.ndarray | None, ...]

    @property
    def table_bytes_f64(self) -> int:
        """Total FP64 bytes of all cone lifting symbol arrays."""
        return int(sum(cs.nbytes for cs in self.cone_symbols))


def upload_monomial_lifting_ops(
    queue: cl.CommandQueue,
    spec: PlaneWaveLiftingSpec,
    rule: Any,
    box_extent: float,
    work_dtype: np.dtype[Any],
) -> MonomialLiftingDeviceOps:
    """Evaluate and upload per-cone lifting symbols for *spec* on *queue*."""
    dt = np.dtype(work_dtype)
    n_cones = 2 * spec.dim
    cone_syms: list[ConeLiftingSymbol] = []
    mono_consts: list[float] = []
    s00_r_d: list[pyopencl.array.Array] = []
    s00_i_d: list[pyopencl.array.Array] = []
    s01_r_d: list[pyopencl.array.Array | None] = []
    s01_i_d: list[pyopencl.array.Array | None] = []
    s11_r_d: list[pyopencl.array.Array | None] = []
    s11_i_d: list[pyopencl.array.Array | None] = []
    s00_r_h: list[np.ndarray] = []
    s00_i_h: list[np.ndarray] = []
    s01_r_h: list[np.ndarray | None] = []
    s01_i_h: list[np.ndarray | None] = []
    s11_r_h: list[np.ndarray | None] = []
    s11_i_h: list[np.ndarray | None] = []

    for c_id in range(n_cones):
        cs = spec.eval_cone_symbol(rule, c_id, box_extent)
        cone_syms.append(cs)
        mono_consts.append(cs.monopole_const)

        a00r = np.ascontiguousarray(cs.s00_re, dtype=dt)
        a00i = np.ascontiguousarray(cs.s00_im, dtype=dt)
        s00_r_h.append(a00r)
        s00_i_h.append(a00i)
        s00_r_d.append(cla.to_device(queue, a00r))
        s00_i_d.append(cla.to_device(queue, a00i))

        if (
            cs.s01_re is not None
            and cs.s01_im is not None
            and cs.s11_re is not None
            and cs.s11_im is not None
        ):
            a01r = np.ascontiguousarray(cs.s01_re, dtype=dt)
            a01i = np.ascontiguousarray(cs.s01_im, dtype=dt)
            a11r = np.ascontiguousarray(cs.s11_re, dtype=dt)
            a11i = np.ascontiguousarray(cs.s11_im, dtype=dt)
            s01_r_h.append(a01r)
            s01_i_h.append(a01i)
            s11_r_h.append(a11r)
            s11_i_h.append(a11i)
            s01_r_d.append(cla.to_device(queue, a01r))
            s01_i_d.append(cla.to_device(queue, a01i))
            s11_r_d.append(cla.to_device(queue, a11r))
            s11_i_d.append(cla.to_device(queue, a11i))
        else:
            s01_r_h.append(None)
            s01_i_h.append(None)
            s11_r_h.append(None)
            s11_i_h.append(None)
            s01_r_d.append(None)
            s01_i_d.append(None)
            s11_r_d.append(None)
            s11_i_d.append(None)

    return MonomialLiftingDeviceOps(
        spec=spec,
        work_dtype=dt,
        global_scale=spec.global_scale(box_extent),
        cone_symbols=tuple(cone_syms),
        monopole_const_by_cone=tuple(mono_consts),
        s00_re_dev=tuple(s00_r_d),
        s00_im_dev=tuple(s00_i_d),
        s01_re_dev=tuple(s01_r_d),
        s01_im_dev=tuple(s01_i_d),
        s11_re_dev=tuple(s11_r_d),
        s11_im_dev=tuple(s11_i_d),
        s00_re_host=tuple(s00_r_h),
        s00_im_host=tuple(s00_i_h),
        s01_re_host=tuple(s01_r_h),
        s01_im_host=tuple(s01_i_h),
        s11_re_host=tuple(s11_r_h),
        s11_im_host=tuple(s11_i_h),
    )


def apply_cone_lifting_opencl(
    queue: cl.CommandQueue,
    lifting_ops: MonomialLiftingDeviceOps,
    cone_id: int,
    transform: str,
    dt: np.dtype[Any],
    v0_re: pyopencl.array.Array,
    v0_im: pyopencl.array.Array,
    out0_re: pyopencl.array.Array,
    out0_im: pyopencl.array.Array,
    *,
    v1_re: pyopencl.array.Array | None = None,
    v1_im: pyopencl.array.Array | None = None,
    out1_re: pyopencl.array.Array | None = None,
    out1_im: pyopencl.array.Array | None = None,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply per-cone symbolic lifting on OpenCL between E2E and E2T."""
    n_b, n_exp_ax = int(v0_re.shape[0]), int(v0_re.shape[1])
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    if lifting_ops.spec.n_channels == 1:
        return launch_2d(
            taylor_exp_lift_1ch_schedule,
            queue,
            transform,
            n_exp_ax,
            n_b,
            spec_3,
            {
                "v_re": v0_re,
                "v_im": v0_im,
                "sym_re": lifting_ops.s00_re_dev[cone_id],
                "sym_im": lifting_ops.s00_im_dev[cone_id],
                "out_re": out0_re,
                "out_im": out0_im,
            },
            wait_for=wait_for,
        )
    assert (
        v1_re is not None
        and v1_im is not None
        and out1_re is not None
        and out1_im is not None
    )
    s01r = lifting_ops.s01_re_dev[cone_id]
    s01i = lifting_ops.s01_im_dev[cone_id]
    s11r = lifting_ops.s11_re_dev[cone_id]
    s11i = lifting_ops.s11_im_dev[cone_id]
    assert (
        s01r is not None
        and s01i is not None
        and s11r is not None
        and s11i is not None
    )
    return launch_2d(
        taylor_exp_lift_2ch_schedule,
        queue,
        transform,
        n_exp_ax,
        n_b,
        spec_3,
        {
            "v0_re": v0_re,
            "v0_im": v0_im,
            "v1_re": v1_re,
            "v1_im": v1_im,
            "s00_re": lifting_ops.s00_re_dev[cone_id],
            "s00_im": lifting_ops.s00_im_dev[cone_id],
            "s01_re": s01r,
            "s01_im": s01i,
            "s11_re": s11r,
            "s11_im": s11i,
            "o0_re": out0_re,
            "o0_im": out0_im,
            "o1_re": out1_re,
            "o1_im": out1_im,
        },
        wait_for=wait_for,
    )


def apply_cone_lifting_native_c(
    lifting_ops: MonomialLiftingDeviceOps,
    cone_id: int,
    dt_str: str,
    v0_re: np.ndarray,
    v0_im: np.ndarray,
    out0_re: np.ndarray,
    out0_im: np.ndarray,
    *,
    v1_re: np.ndarray | None = None,
    v1_im: np.ndarray | None = None,
    out1_re: np.ndarray | None = None,
    out1_im: np.ndarray | None = None,
) -> None:
    """Apply per-cone symbolic lifting on Native-C AVX-512 between E2E and E2T."""
    if lifting_ops.spec.n_channels == 1:
        _lift_1ch_c_knl(dt_str)(
            v_re=v0_re,
            v_im=v0_im,
            sym_re=lifting_ops.s00_re_host[cone_id],
            sym_im=lifting_ops.s00_im_host[cone_id],
            out_re=out0_re,
            out_im=out0_im,
        )
        return
    assert (
        v1_re is not None
        and v1_im is not None
        and out1_re is not None
        and out1_im is not None
    )
    s01r = lifting_ops.s01_re_host[cone_id]
    s01i = lifting_ops.s01_im_host[cone_id]
    s11r = lifting_ops.s11_re_host[cone_id]
    s11i = lifting_ops.s11_im_host[cone_id]
    assert (
        s01r is not None
        and s01i is not None
        and s11r is not None
        and s11i is not None
    )
    _lift_2ch_c_knl(dt_str)(
        v0_re=v0_re,
        v0_im=v0_im,
        v1_re=v1_re,
        v1_im=v1_im,
        s00_re=lifting_ops.s00_re_host[cone_id],
        s00_im=lifting_ops.s00_im_host[cone_id],
        s01_re=s01r,
        s01_im=s01i,
        s11_re=s11r,
        s11_im=s11i,
        o0_re=out0_re,
        o0_im=out0_im,
        o1_re=out1_re,
        o1_im=out1_im,
    )


def apply_cone_monopole_opencl(
    queue: cl.CommandQueue,
    lifting_ops: MonomialLiftingDeviceOps,
    plan_lv: Any,
    mdev: Any,
    mp_lev: pyopencl.array.Array,
    loc_lev: pyopencl.array.Array,
    *,
    transform: str,
    dt: np.dtype[Any],
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply per-cone analytic monopole constants (2D Stokeslet/Elasticity) on
    OpenCL."""
    evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    b_norm_sq = float(mdev.ops.monopole_b_norm) ** 2
    for c_id, c_const in enumerate(lifting_ops.monopole_const_by_cone):
        if abs(c_const) <= 0.0:
            continue
        csr_c = plan_lv.direct_cones[c_id]
        if csr_c.n_pairs == 0 or csr_c.pair_sbox_rows is None:
            continue
        const_sc = dt.type(lifting_ops.global_scale * c_const * b_norm_sq)
        evt = launch_1d(
            taylor_biharmonic_monopole_csr_schedule,
            queue,
            transform,
            spec_3,
            {
                "mpole": mp_lev,
                "pair_sbox": csr_c.pair_sbox_rows,
                "zero_mode": mdev.zero_mode_dev,
                "const_scale": const_sc,
                "loc": loc_lev,
            },
            wait_for=[evt],
        )
    return evt


def apply_cone_monopole_native_c(
    lifting_ops: MonomialLiftingDeviceOps,
    plan_lv: Any,
    mh: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    dt_str: str,
    monopole_knl: NativeCKernel,
) -> None:
    """Apply per-cone analytic monopole constants (2D Stokeslet/Elasticity) on
    Native-C."""
    _ = dt_str
    b_norm_sq = float(mh.ops.monopole_b_norm) ** 2
    for c_id, c_const in enumerate(lifting_ops.monopole_const_by_cone):
        if abs(c_const) <= 0.0:
            continue
        csr_c = plan_lv.direct_cones[c_id]
        if csr_c.n_pairs == 0 or csr_c.pair_sbox_rows is None:
            continue
        const_sc = float(lifting_ops.global_scale * c_const * b_norm_sq)
        monopole_knl(
            mpole=mp_lev,
            pair_sbox=csr_c.pair_sbox_rows,
            zero_mode=mh.zero_mode,
            const_scale=const_sc,
            loc=loc_lev,
        )


# ---------------------------------------------------------------------------
# 8. Shared-T2E/E2E Vector/Tensor Lifted TaylorM2L Engine
# ---------------------------------------------------------------------------


@dataclass
class _VectorConeLiftingTables:
    """Packed ``(n_out, n_src, n_exp)`` symbol tensors for one level."""

    global_scale: float
    monopole_const_by_cone: tuple[np.ndarray, ...]  # each (n_out, n_src)
    # Per-cone 0-offset 1D OpenCL symbol arrays indexed [cone_id][i][j]
    s00_re_dev_grid: tuple[tuple[tuple[pyopencl.array.Array, ...], ...], ...]
    s00_im_dev_grid: tuple[tuple[tuple[pyopencl.array.Array, ...], ...], ...]
    s01_re_dev_grid: tuple[tuple[tuple[pyopencl.array.Array, ...], ...] | None, ...]
    s01_im_dev_grid: tuple[tuple[tuple[pyopencl.array.Array, ...], ...] | None, ...]
    s11_re_dev_grid: tuple[tuple[tuple[pyopencl.array.Array, ...], ...] | None, ...]
    s11_im_dev_grid: tuple[tuple[tuple[pyopencl.array.Array, ...], ...] | None, ...]
    # Contiguous 3D (n_out, n_src, n_exp) host tensors for fused Native-C
    s00_re_host: tuple[np.ndarray, ...]
    s00_im_host: tuple[np.ndarray, ...]
    s01_re_host: tuple[np.ndarray | None, ...]
    s01_im_host: tuple[np.ndarray | None, ...]
    s11_re_host: tuple[np.ndarray | None, ...]
    s11_im_host: tuple[np.ndarray | None, ...]
    table_bytes_f64: int


def _build_vector_lifting_tables(
    queue: cl.CommandQueue,
    specs_grid: tuple[tuple[PlaneWaveLiftingSpec, ...], ...],
    rule: Any,
    box_extent: float,
    work_dtype: np.dtype[Any],
) -> _VectorConeLiftingTables:
    """Build packed ``(n_out, n_src, n_exp)`` lifting tensors for a level."""
    n_out = len(specs_grid)
    n_src = len(specs_grid[0])
    spec0 = specs_grid[0][0]
    n_cones = 2 * spec0.dim
    n_ch = spec0.n_channels
    dt = np.dtype(work_dtype)
    ref_scale = spec0.global_scale(box_extent)
    if abs(ref_scale) < 1e-300:
        ref_scale = 1.0

    s00_rd: list[tuple[tuple[pyopencl.array.Array, ...], ...]] = []
    s00_id: list[tuple[tuple[pyopencl.array.Array, ...], ...]] = []
    s01_rd: list[tuple[tuple[pyopencl.array.Array, ...], ...] | None] = []
    s01_id: list[tuple[tuple[pyopencl.array.Array, ...], ...] | None] = []
    s11_rd: list[tuple[tuple[pyopencl.array.Array, ...], ...] | None] = []
    s11_id: list[tuple[tuple[pyopencl.array.Array, ...], ...] | None] = []
    s00_rh: list[np.ndarray] = []
    s00_ih: list[np.ndarray] = []
    s01_rh: list[np.ndarray | None] = []
    s01_ih: list[np.ndarray | None] = []
    s11_rh: list[np.ndarray | None] = []
    s11_ih: list[np.ndarray | None] = []
    mono_list: list[np.ndarray] = []
    total_f64 = 0

    for c_id in range(n_cones):
        ax = c_id // 2
        n_exp_ax = int(rule.mode_counts_by_axis[ax])
        a00r = np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
        a00i = np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
        a01r = (
            np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
            if n_ch == 2
            else None
        )
        a01i = (
            np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
            if n_ch == 2
            else None
        )
        a11r = (
            np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
            if n_ch == 2
            else None
        )
        a11i = (
            np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
            if n_ch == 2
            else None
        )
        m_mat = np.zeros((n_out, n_src), dtype=np.float64)

        for i in range(n_out):
            for j in range(n_src):
                sp_ij = specs_grid[i][j]
                rel_sc = sp_ij.global_scale(box_extent) / ref_scale
                cs = sp_ij.eval_cone_symbol(rule, c_id, box_extent)
                a00r[i, j] = rel_sc * cs.s00_re
                a00i[i, j] = rel_sc * cs.s00_im
                m_mat[i, j] = rel_sc * cs.monopole_const
                if n_ch == 2:
                    assert (
                        a01r is not None
                        and a01i is not None
                        and a11r is not None
                        and a11i is not None
                        and cs.s01_re is not None
                        and cs.s01_im is not None
                        and cs.s11_re is not None
                        and cs.s11_im is not None
                    )
                    a01r[i, j] = rel_sc * cs.s01_re
                    a01i[i, j] = rel_sc * cs.s01_im
                    a11r[i, j] = rel_sc * cs.s11_re
                    a11i[i, j] = rel_sc * cs.s11_im

        total_f64 += a00r.nbytes + a00i.nbytes
        b00r = np.ascontiguousarray(a00r, dtype=dt)
        b00i = np.ascontiguousarray(a00i, dtype=dt)
        s00_rh.append(b00r)
        s00_ih.append(b00i)
        s00_rd.append(
            tuple(
                tuple(
                    cla.to_device(queue, np.ascontiguousarray(b00r[i, j]))
                    for j in range(n_src)
                )
                for i in range(n_out)
            )
        )
        s00_id.append(
            tuple(
                tuple(
                    cla.to_device(queue, np.ascontiguousarray(b00i[i, j]))
                    for j in range(n_src)
                )
                for i in range(n_out)
            )
        )
        mono_list.append(m_mat)

        if n_ch == 2:
            assert (
                a01r is not None
                and a01i is not None
                and a11r is not None
                and a11i is not None
            )
            total_f64 += a01r.nbytes + a01i.nbytes + a11r.nbytes + a11i.nbytes
            b01r = np.ascontiguousarray(a01r, dtype=dt)
            b01i = np.ascontiguousarray(a01i, dtype=dt)
            b11r = np.ascontiguousarray(a11r, dtype=dt)
            b11i = np.ascontiguousarray(a11i, dtype=dt)
            s01_rh.append(b01r)
            s01_ih.append(b01i)
            s11_rh.append(b11r)
            s11_ih.append(b11i)
            s01_rd.append(
                tuple(
                    tuple(
                        cla.to_device(queue, np.ascontiguousarray(b01r[i, j]))
                        for j in range(n_src)
                    )
                    for i in range(n_out)
                )
            )
            s01_id.append(
                tuple(
                    tuple(
                        cla.to_device(queue, np.ascontiguousarray(b01i[i, j]))
                        for j in range(n_src)
                    )
                    for i in range(n_out)
                )
            )
            s11_rd.append(
                tuple(
                    tuple(
                        cla.to_device(queue, np.ascontiguousarray(b11r[i, j]))
                        for j in range(n_src)
                    )
                    for i in range(n_out)
                )
            )
            s11_id.append(
                tuple(
                    tuple(
                        cla.to_device(queue, np.ascontiguousarray(b11i[i, j]))
                        for j in range(n_src)
                    )
                    for i in range(n_out)
                )
            )
        else:
            s01_rh.append(None)
            s01_ih.append(None)
            s11_rh.append(None)
            s11_ih.append(None)
            s01_rd.append(None)
            s01_id.append(None)
            s11_rd.append(None)
            s11_id.append(None)

    return _VectorConeLiftingTables(
        global_scale=ref_scale,
        monopole_const_by_cone=tuple(mono_list),
        s00_re_dev_grid=tuple(s00_rd),
        s00_im_dev_grid=tuple(s00_id),
        s01_re_dev_grid=tuple(s01_rd),
        s01_im_dev_grid=tuple(s01_id),
        s11_re_dev_grid=tuple(s11_rd),
        s11_im_dev_grid=tuple(s11_id),
        s00_re_host=tuple(s00_rh),
        s00_im_host=tuple(s00_ih),
        s01_re_host=tuple(s01_rh),
        s01_im_host=tuple(s01_ih),
        s11_re_host=tuple(s11_rh),
        s11_im_host=tuple(s11_ih),
        table_bytes_f64=int(total_f64),
    )
