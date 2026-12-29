# SPDX-License-Identifier: MIT
"""Separable Sum-of-Gaussians 3D List 1 table application and builder."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from volumential.fmm.list1_sog_table._expansion import (
    _build_1d_gaussian_matrices,
    _pack_term_group,
    _prepare_loopty_group,
    build_sog_kernel_expansion,
    sog_native_c_available,
)
from volumential.fmm.list1_sog_table._types import (
    _MAX_C_Q,
    ApplyBackend,
    List1SOGConfig,
    SOGFlopReport,
    SOGKernelExpansion,
    SOGMemoryReport,
    _apply_parity_1d_last,
    _centrosymmetric_parity_blocks,
    _gl_second_derivative_1d,
    _LooptyGroupCache,
    _PackedTermGroup,
    _validate_kernel_and_param,
)


class List1SOGTable:
    """Separable Sum-of-Gaussians 3D List 1 near-field interaction table.

    Stores only :math:`O(M q^2)` 1D factor scalars shared across all 27 3D
    colleague box offsets (via parity-folded :math:`\\Delta = 0` matrices,
    compressed :math:`\\Delta = +1` factors reused for :math:`\\Delta = -1`
    by index reversal, and an exact analytic large-:math:`\\alpha` Laplacian
    tail correction).

    Construct via :func:`build_list1_sog_table`.
    """

    def __init__(
        self,
        *,
        config: List1SOGConfig,
        dtype: np.dtype[Any],
        expansion: SOGKernelExpansion,
        real_group: _PackedTermGroup,
        complex_group: _PackedTermGroup,
        d2_e: np.ndarray,
        d2_o: np.ndarray,
    ) -> None:
        self.config = config
        self.dtype = np.dtype(dtype)
        self.quad_order = int(config.quad_order)
        self.n_q = self.quad_order**3
        self.expansion = expansion
        self._real_group = real_group
        self._complex_group = complex_group
        self._real_loopty = _prepare_loopty_group(real_group)
        self._complex_loopty = _prepare_loopty_group(complex_group)
        self._d2_e = np.ascontiguousarray(d2_e, dtype=np.float64)
        self._d2_o = np.ascontiguousarray(d2_o, dtype=np.float64)

    @property
    def n_terms(self) -> int:
        """Total number of Gaussian terms (real + complex)."""
        return self._real_group.n_terms + self._complex_group.n_terms

    def _apply_offbox_1d_last(
        self,
        grp: _PackedTermGroup,
        m: int,
        delta_1d: int,
        arr: np.ndarray,
    ) -> np.ndarray:
        """Apply 1D off-box factor ``delta_1d in (-1, +1)`` along the last axis."""
        q = grp.q
        mode = int(grp.off_mode[m])
        if mode == 1:
            r = int(grp.off_rank[m])
            u_m = grp.u_flat[
                int(grp.off_u_pos[m]) : int(grp.off_u_pos[m]) + q * r
            ].reshape(q, r)
            v_m = grp.v_flat[
                int(grp.off_v_pos[m]) : int(grp.off_v_pos[m]) + r * q
            ].reshape(r, q)
            if delta_1d == 1:
                return (arr @ v_m.T) @ u_m.T
            # delta_1d == -1: exact index reversal on both input and output
            return ((arr[..., ::-1] @ v_m.T) @ u_m.T)[..., ::-1]
        gp_m = grp.d_flat[
            int(grp.off_d_pos[m]) : int(grp.off_d_pos[m]) + q * q
        ].reshape(q, q)
        if delta_1d == 1:
            return arr @ gp_m.T
        return (arr[..., ::-1] @ gp_m.T)[..., ::-1]

    def _apply_1d_axis_last(
        self,
        grp: _PackedTermGroup,
        m: int,
        delta_1d: int,
        arr: np.ndarray,
    ) -> np.ndarray | None:
        """Apply 1D operator for ``delta_1d in (-1, 0, +1)`` on the last axis."""
        if delta_1d == 0:
            return _apply_parity_1d_last(arr, grp.e_blocks[m], grp.o_blocks[m])
        if int(grp.off_mode[m]) == 0:
            return None
        return self._apply_offbox_1d_last(grp, m, delta_1d, arr)

    def _apply_laplacian_3d_numpy(self, arr_3d: np.ndarray) -> np.ndarray:
        """Apply 3D Laplacian ``(D2 x I x I + I x D2 x I + I x I x D2)``."""
        # arr_3d has shape (..., q, q, q)
        out = _apply_parity_1d_last(arr_3d, self._d2_e, self._d2_o)
        y_sw = np.swapaxes(arr_3d, -2, -1)
        out = out + np.swapaxes(
            _apply_parity_1d_last(y_sw, self._d2_e, self._d2_o), -2, -1
        )
        x_sw = np.swapaxes(arr_3d, -3, -1)
        out = out + np.swapaxes(
            _apply_parity_1d_last(x_sw, self._d2_e, self._d2_o), -3, -1
        )
        return out

    def _apply_group_grid_numpy(
        self,
        grp: _PackedTermGroup,
        f_4d: np.ndarray,
        out_4d: np.ndarray,
        *,
        periodic: bool,
    ) -> None:
        """Pure-NumPy 3-stage separable grid sweep for one term group."""
        if grp.n_terms == 0:
            return

        def _sweep_axis(
            src: np.ndarray, axis_box: int, m: int
        ) -> np.ndarray:
            """Apply 1D stencil along box axis *axis_box* and last node axis."""
            res = _apply_parity_1d_last(src, grp.e_blocks[m], grp.o_blocks[m])
            if int(grp.off_mode[m]) == 0:
                return res
            # delta = +1 => target_b = source_b + 1 => source_b = target_b - 1
            if periodic:
                s_prev = np.roll(src, 1, axis=axis_box)
                s_next = np.roll(src, -1, axis=axis_box)
                res = res + self._apply_offbox_1d_last(grp, m, 1, s_prev)
                res = res + self._apply_offbox_1d_last(grp, m, -1, s_next)
            else:
                n_ax = src.shape[axis_box]
                if n_ax > 1:
                    sl_t_p = [slice(None)] * 6
                    sl_s_p = [slice(None)] * 6
                    sl_t_p[axis_box] = slice(1, n_ax)
                    sl_s_p[axis_box] = slice(0, n_ax - 1)
                    res[tuple(sl_t_p)] += self._apply_offbox_1d_last(
                        grp, m, 1, src[tuple(sl_s_p)]
                    )
                    sl_t_n = [slice(None)] * 6
                    sl_s_n = [slice(None)] * 6
                    sl_t_n[axis_box] = slice(0, n_ax - 1)
                    sl_s_n[axis_box] = slice(1, n_ax)
                    res[tuple(sl_t_n)] += self._apply_offbox_1d_last(
                        grp, m, -1, src[tuple(sl_s_n)]
                    )
            return res

        for m in range(grp.n_terms):
            # Stage 1: Z-sweep on f_4d (nx, ny, nz, ix, iy, sz) -> (..., ix, iy, tz)
            t1 = _sweep_axis(f_4d, 2, m)
            # Stage 2: Y-sweep: move sy to last -> (..., ix, tz, sy)
            t2 = _sweep_axis(np.swapaxes(t1, 4, 5), 1, m)
            # Stage 3: X-sweep: move sx to last -> (..., ty, tz, sx)
            t3 = _sweep_axis(np.swapaxes(t2, 3, 5), 0, m)
            # Restore (nx, ny, nz, tx, ty, tz):
            # swap(4,5) -> (..., ix, tz, ty); swap(3,5) -> (..., ty, tz, ix);
            # contract last -> (..., ty, tz, tx); transpose -> (..., tx, ty, tz)
            out_4d += grp.weights[m] * np.transpose(t3, (0, 1, 2, 5, 3, 4))

    def _apply_grid_numpy(
        self, f_grid: np.ndarray, *, periodic: bool
    ) -> np.ndarray:
        """Pure-NumPy 3-stage separable List 1 grid evaluation."""
        nx, ny, nz, _ = f_grid.shape
        q = self.quad_order
        out_dt = np.result_type(f_grid.dtype, self.dtype)
        f6 = f_grid.reshape(nx, ny, nz, q, q, q)
        out6 = np.zeros((nx, ny, nz, q, q, q), dtype=out_dt)

        # Analytic large-alpha tail correction (c0, c1, c2)
        c0, c1, c2 = self.expansion.tail_moments
        if c0 != 0.0:
            out6 += c0 * f6
        if c1 != 0.0 or c2 != 0.0:
            lap1 = self._apply_laplacian_3d_numpy(f6)
            if c1 != 0.0:
                out6 += c1 * lap1
            if c2 != 0.0:
                out6 += c2 * self._apply_laplacian_3d_numpy(lap1)

        self._apply_group_grid_numpy(
            self._real_group, f6, out6, periodic=periodic
        )
        if self._complex_group.n_terms > 0:
            self._apply_group_grid_numpy(
                self._complex_group, f6, out6, periodic=periodic
            )
        return np.ascontiguousarray(out6.reshape(nx, ny, nz, self.n_q), dtype=out_dt)

    def _apply_loopty_group(
        self,
        cache: _LooptyGroupCache,
        f_3d: np.ndarray,
        out_3d: np.ndarray,
        *,
        grid_shape: tuple[int, int, int],
        periodic: bool,
    ) -> None:
        """Apply one term group via 3-stage term-batched Loopty Native-C kernels."""
        from volumential.fmm._list1_sog_kernels import (
            grid_axis_neighbor_indices,
            native_c_sog_kernel,
        )

        n_boxes = int(f_3d.shape[0])
        if n_boxes == 0:
            return
        q = self.quad_order
        q2 = q * q
        is_odd = bool(q & 1)
        dt_str = cache.dtype.str
        is_c = cache.dtype.kind == "c"
        real_dt = np.dtype(np.float64 if is_c else cache.dtype)
        use_par = n_boxes >= 32
        nqo_hint: int | None = (q // 2) if q <= 10 else None
        nqr_hint: int | None = q2 if q <= 10 else None

        def _alloc(shape: tuple[int, ...]) -> Any:
            if is_c:
                return (
                    np.empty(shape, dtype=real_dt),
                    np.empty(shape, dtype=real_dt),
                )
            return np.empty(shape, dtype=real_dt)

        def _reshape_buf(buf: Any, shape: tuple[int, ...]) -> Any:
            if is_c:
                return (buf[0].reshape(shape), buf[1].reshape(shape))
            return buf.reshape(shape)

        def _copy_in(buf: Any, arr: np.ndarray) -> None:
            if is_c:
                buf[0][:] = arr.real
                buf[1][:] = arr.imag
            else:
                buf[:] = arr

        def _bind_knl(knl: Any, **kw: Any) -> Any:
            if not is_c:
                return knl.bind(**kw)
            split_kw: dict[str, Any] = {}
            for name, val in kw.items():
                if isinstance(val, tuple) and len(val) == 2:
                    split_kw[f"{name}_re"] = val[0]
                    split_kw[f"{name}_im"] = val[1]
                else:
                    split_kw[name] = val
            return knl.bind(**split_kw)

        # Allocate call-scoped bound workspaces (released when apply returns so
        # the shared List1SOGTable does not retain per-grid work arrays across
        # calls; binding once here still amortizes across all SOG terms).
        f_buf = _alloc((n_boxes, q, q2))
        out_buf = _alloc((n_boxes, q2, q))
        t1 = _alloc((n_boxes, q2, q))
        t2 = _alloc((n_boxes, q2, q))
        t1_v = _reshape_buf(t1, (n_boxes, q, q2))
        t2_v = _reshape_buf(t2, (n_boxes, q, q2))
        q_ev = (q + 1) // 2
        q_od = q // 2
        em_buf = _alloc((q_ev, q_ev))
        om_buf = _alloc((q_od, q_od))
        w_buf = _alloc((1,))
        k_kw = {
            "is_odd": is_odd,
            "parallel": use_par,
            "nqo_hint": nqo_hint,
            "nqr_hint": nqr_hint,
        }

        self_bound: tuple[Any, Any, Any] | None = None
        if cache.self_weights.size > 0:
            ksw = native_c_sog_kernel("self_rot_write", dt_str, **k_kw)
            ksa = native_c_sog_kernel("self_rot_accum", dt_str, **k_kw)
            self_bound = (
                _bind_knl(ksw, src=f_buf, e_blk=em_buf, o_blk=om_buf, dst=t1),
                _bind_knl(ksw, src=t1_v, e_blk=em_buf, o_blk=om_buf, dst=t2),
                _bind_knl(
                    ksa,
                    src=t2_v,
                    e_blk=em_buf,
                    o_blk=om_buf,
                    w_arr=w_buf,
                    dst=out_buf,
                ),
            )

        dense_plan: tuple[Any, Any, Any, Any, Any] | None = None
        lr_plans: list[tuple[Any, Any, Any, Any, Any, Any, Any, Any]] = []
        if cache.dense_batch is not None or cache.lowrank_batches:
            nb_ax = [
                grid_axis_neighbor_indices(
                    grid_shape, ax, periodic=periodic, dtype_str="<f8"
                )
                for ax in range(3)
            ]
            zero_s = (
                np.zeros(n_boxes, dtype=real_dt) if is_c else None
            )
            if zero_s is not None:
                zero_s.setflags(write=False)

            def _nb_scale(s_arr: np.ndarray) -> Any:
                return (s_arr, zero_s) if is_c else s_arr

            p0, sp0, n0, sn0 = (
                nb_ax[0][0],
                _nb_scale(nb_ax[0][1]),
                nb_ax[0][2],
                _nb_scale(nb_ax[0][3]),
            )
            p1, sp1, n1, sn1 = (
                nb_ax[1][0],
                _nb_scale(nb_ax[1][1]),
                nb_ax[1][2],
                _nb_scale(nb_ax[1][3]),
            )
            p2, sp2, n2, sn2 = (
                nb_ax[2][0],
                _nb_scale(nb_ax[2][1]),
                nb_ax[2][2],
                _nb_scale(nb_ax[2][3]),
            )

            if cache.dense_batch is not None:
                kdw = native_c_sog_kernel(
                    "coupled_dense_write", dt_str, **k_kw
                )
                kda = native_c_sog_kernel(
                    "coupled_dense_accum", dt_str, **k_kw
                )
                gp_buf = _alloc((q, q))
                gn_buf = _alloc((q, q))
                dense_plan = (
                    gp_buf,
                    gn_buf,
                    _bind_knl(
                        kdw,
                        src=f_buf,
                        prev_idx=p0,
                        prev_scale=sp0,
                        next_idx=n0,
                        next_scale=sn0,
                        e_blk=em_buf,
                        o_blk=om_buf,
                        g_pos=gp_buf,
                        g_neg=gn_buf,
                        dst=t1,
                    ),
                    _bind_knl(
                        kdw,
                        src=t1_v,
                        prev_idx=p1,
                        prev_scale=sp1,
                        next_idx=n1,
                        next_scale=sn1,
                        e_blk=em_buf,
                        o_blk=om_buf,
                        g_pos=gp_buf,
                        g_neg=gn_buf,
                        dst=t2,
                    ),
                    _bind_knl(
                        kda,
                        src=t2_v,
                        prev_idx=p2,
                        prev_scale=sp2,
                        next_idx=n2,
                        next_scale=sn2,
                        e_blk=em_buf,
                        o_blk=om_buf,
                        g_pos=gp_buf,
                        g_neg=gn_buf,
                        w_arr=w_buf,
                        dst=out_buf,
                    ),
                )

            for lb in cache.lowrank_batches:
                klw = native_c_sog_kernel(
                    "coupled_lowrank_write", dt_str, **k_kw
                )
                kla = native_c_sog_kernel(
                    "coupled_lowrank_accum", dt_str, **k_kw
                )
                up_buf = _alloc((q, lb.rank))
                vp_buf = _alloc((lb.rank, q))
                un_buf = _alloc((q, lb.rank))
                vn_buf = _alloc((lb.rank, q))
                lr_plans.append(
                    (
                        lb,
                        up_buf,
                        vp_buf,
                        un_buf,
                        vn_buf,
                        _bind_knl(
                            klw,
                            src=f_buf,
                            prev_idx=p0,
                            prev_scale=sp0,
                            next_idx=n0,
                            next_scale=sn0,
                            e_blk=em_buf,
                            o_blk=om_buf,
                            u_pos=up_buf,
                            v_pos=vp_buf,
                            u_neg=un_buf,
                            v_neg=vn_buf,
                            dst=t1,
                        ),
                        _bind_knl(
                            klw,
                            src=t1_v,
                            prev_idx=p1,
                            prev_scale=sp1,
                            next_idx=n1,
                            next_scale=sn1,
                            e_blk=em_buf,
                            o_blk=om_buf,
                            u_pos=up_buf,
                            v_pos=vp_buf,
                            u_neg=un_buf,
                            v_neg=vn_buf,
                            dst=t2,
                        ),
                        _bind_knl(
                            kla,
                            src=t2_v,
                            prev_idx=p2,
                            prev_scale=sp2,
                            next_idx=n2,
                            next_scale=sn2,
                            e_blk=em_buf,
                            o_blk=om_buf,
                            u_pos=up_buf,
                            v_pos=vp_buf,
                            u_neg=un_buf,
                            v_neg=vn_buf,
                            w_arr=w_buf,
                            dst=out_buf,
                        ),
                    )
                )

        _copy_in(f_buf, f_3d.reshape(n_boxes, q, q2))
        if is_c:
            out_buf[0].fill(0.0)
            out_buf[1].fill(0.0)
        else:
            out_buf.fill(0.0)

        if self_bound is not None:
            bs0, bs1, bs2 = self_bound
            for m in range(int(cache.self_weights.size)):
                _copy_in(em_buf, cache.self_e_blocks[m])
                _copy_in(om_buf, cache.self_o_blocks[m])
                _copy_in(w_buf, cache.self_weights[m : m + 1])
                bs0()
                bs1()
                bs2()

        if dense_plan is not None and cache.dense_batch is not None:
            db = cache.dense_batch
            gp_buf, gn_buf, bd0, bd1, bd2 = dense_plan
            for m in range(int(db.weights.size)):
                _copy_in(em_buf, db.e_blocks[m])
                _copy_in(om_buf, db.o_blocks[m])
                _copy_in(gp_buf, db.g_pos[m])
                _copy_in(gn_buf, db.g_neg[m])
                _copy_in(w_buf, db.weights[m : m + 1])
                bd0()
                bd1()
                bd2()

        for lb, up_buf, vp_buf, un_buf, vn_buf, bl0, bl1, bl2 in lr_plans:
            for m in range(int(lb.weights.size)):
                _copy_in(em_buf, lb.e_blocks[m])
                _copy_in(om_buf, lb.o_blocks[m])
                _copy_in(up_buf, lb.u_pos[m])
                _copy_in(vp_buf, lb.v_pos[m])
                _copy_in(un_buf, lb.u_neg[m])
                _copy_in(vn_buf, lb.v_neg[m])
                _copy_in(w_buf, lb.weights[m : m + 1])
                bl0()
                bl1()
                bl2()

        if is_c:
            out_3d.real += out_buf[0].reshape(n_boxes, self.n_q)
            out_3d.imag += out_buf[1].reshape(n_boxes, self.n_q)
        else:
            out_3d += out_buf.reshape(n_boxes, self.n_q)

    def _apply_grid_c(
        self,
        f_grid: np.ndarray,
        *,
        periodic: bool,
    ) -> np.ndarray:
        """Compiled Loopty Native-C 3-stage separable List 1 grid evaluation."""
        from volumential.fmm._list1_sog_kernels import native_c_sog_kernel

        nx, ny, nz, _ = f_grid.shape
        n_boxes = nx * ny * nz
        q = self.quad_order
        q2 = q * q
        grid_shape = (nx, ny, nz)
        out_dt = np.result_type(f_grid.dtype, self.dtype)
        c0, c1, c2 = self.expansion.tail_moments
        use_par = True

        def _apply_real_branch(f_real: np.ndarray, out_real: np.ndarray) -> None:
            if n_boxes == 0:
                return
            is_odd = bool(q & 1)
            if c0 != 0.0:
                out_real += c0 * f_real
            if c1 != 0.0 or c2 != 0.0:
                knl_ax = native_c_sog_kernel(
                    "parity_axis", "<f8", is_odd=is_odd, parallel=use_par
                )

                def _box_lap3(arr_4d: np.ndarray) -> np.ndarray:
                    out_lap = np.empty((n_boxes, q, q2), dtype=np.float64)
                    knl_ax(
                        src=arr_4d.reshape(n_boxes, q, q2),
                        e_blk=self._d2_e,
                        o_blk=self._d2_o,
                        dst=out_lap,
                    )
                    res4 = out_lap.reshape(n_boxes, q, q, q)
                    tmp_ax = np.empty((n_boxes, q, q2), dtype=np.float64)
                    knl_ax(
                        src=np.ascontiguousarray(arr_4d.swapaxes(1, 2)).reshape(
                            n_boxes, q, q2
                        ),
                        e_blk=self._d2_e,
                        o_blk=self._d2_o,
                        dst=tmp_ax,
                    )
                    res4 += tmp_ax.reshape(n_boxes, q, q, q).swapaxes(1, 2)
                    knl_ax(
                        src=np.ascontiguousarray(arr_4d.swapaxes(1, 3)).reshape(
                            n_boxes, q, q2
                        ),
                        e_blk=self._d2_e,
                        o_blk=self._d2_o,
                        dst=tmp_ax,
                    )
                    res4 += tmp_ax.reshape(n_boxes, q, q, q).swapaxes(1, 3)
                    return res4

                lap1 = _box_lap3(f_real.reshape(n_boxes, q, q, q))
                if c1 != 0.0:
                    out_real += c1 * lap1.reshape(nx, ny, nz, self.n_q)
                if c2 != 0.0:
                    lap2 = _box_lap3(lap1)
                    out_real += c2 * lap2.reshape(nx, ny, nz, self.n_q)
            self._apply_loopty_group(
                self._real_loopty,
                f_real.reshape(n_boxes, self.n_q),
                out_real.reshape(n_boxes, self.n_q),
                grid_shape=grid_shape,
                periodic=periodic,
            )

        if np.iscomplexobj(f_grid):
            f_c = np.ascontiguousarray(f_grid, dtype=np.complex128)
            f_re = np.ascontiguousarray(f_c.real, dtype=np.float64)
            f_im = np.ascontiguousarray(f_c.imag, dtype=np.float64)
            out_re = np.zeros_like(f_re)
            out_im = np.zeros_like(f_im)
            _apply_real_branch(f_re, out_re)
            _apply_real_branch(f_im, out_im)
            out_c = np.ascontiguousarray(out_re + 1j * out_im, dtype=np.complex128)
            if self._complex_group.n_terms > 0:
                self._apply_loopty_group(
                    self._complex_loopty,
                    f_c.reshape(n_boxes, self.n_q),
                    out_c.reshape(n_boxes, self.n_q),
                    grid_shape=grid_shape,
                    periodic=periodic,
                )
            return out_c

        f_r = np.ascontiguousarray(f_grid, dtype=np.float64)
        out_r = np.zeros_like(f_r)
        _apply_real_branch(f_r, out_r)
        if self._complex_group.n_terms == 0:
            return out_r.astype(out_dt, copy=False)

        f_c = np.ascontiguousarray(f_r, dtype=np.complex128)
        out_c = np.ascontiguousarray(out_r, dtype=np.complex128)
        self._apply_loopty_group(
            self._complex_loopty,
            f_c.reshape(n_boxes, self.n_q),
            out_c.reshape(n_boxes, self.n_q),
            grid_shape=grid_shape,
            periodic=periodic,
        )
        return out_c

    def apply_grid(
        self,
        f_grid: np.ndarray,
        *,
        periodic: bool = False,
        backend: ApplyBackend = "auto",
    ) -> np.ndarray:
        """Apply the 3D List 1 operator to a uniform ``(nx, ny, nz, q^3)`` grid.

        Executes the 3-stage separable X/Y/Z sweep across all colleague boxes
        using the compiled Loopty Native-C + OpenMP kernels when available (or
        the exact pure-NumPy fallback).

        :arg f_grid: Nodal source densities of shape ``(nx, ny, nz, q^3)``.
        :arg periodic: If ``True``, wrap neighbor indices periodically;
            otherwise use free-space open boundaries.
        :arg backend: ``"auto"`` (Loopty Native-C if available, else NumPy),
            ``"c"`` (require Loopty Native-C), or ``"numpy"`` (pure NumPy).
        :returns: List 1 potentials of shape ``(nx, ny, nz, q^3)``.
        """
        arr = np.asarray(f_grid)
        if arr.ndim != 4 or arr.shape[3] != self.n_q:
            raise ValueError(
                f"Expected f_grid shape (nx, ny, nz, {self.n_q}), got {arr.shape}"
            )
        if backend not in ("auto", "c", "numpy"):
            raise ValueError(
                f"backend must be 'auto', 'c', or 'numpy', got {backend!r}"
            )
        if backend != "numpy" and self.quad_order <= _MAX_C_Q:
            if sog_native_c_available():
                return self._apply_grid_c(arr, periodic=periodic)
            if backend == "c":
                raise RuntimeError(
                    "C99 backend requested but no C99 compiler is available"
                )
        elif backend == "c":
            raise RuntimeError(
                f"C99 backend supports quad_order <= {_MAX_C_Q}, "
                f"got {self.quad_order}"
            )
        return self._apply_grid_numpy(arr, periodic=periodic)

    def apply_offset(
        self, delta: tuple[int, int, int], f_boxes: np.ndarray
    ) -> np.ndarray:
        """Apply a single 3D List 1 offset ``delta`` to ``(..., q^3)`` boxes.

        :arg delta: Integer offset ``target_box - source_box`` in
            ``{-1, 0, 1}^3``.
        :arg f_boxes: Nodal source densities with trailing dimension ``q^3``.
        :returns: Target potentials of the same shape as *f_boxes*.
        """
        dx, dy, dz = int(delta[0]), int(delta[1]), int(delta[2])
        if max(abs(dx), abs(dy), abs(dz)) > 1:
            raise ValueError(
                f"delta must lie in {{-1, 0, 1}}^3, got {delta!r}"
            )
        arr = np.asarray(f_boxes)
        if arr.shape[-1] != self.n_q:
            raise ValueError(
                f"Expected trailing axis {self.n_q}, got shape {arr.shape}"
            )
        lead = arr.shape[:-1]
        q = self.quad_order
        out_dt = np.result_type(arr.dtype, self.dtype)
        f3 = arr.reshape(*lead, q, q, q)
        out3 = np.zeros((*lead, q, q, q), dtype=out_dt)

        for grp in (self._real_group, self._complex_group):
            for m in range(grp.n_terms):
                t1 = self._apply_1d_axis_last(grp, m, dz, f3)
                if t1 is None:
                    continue
                t2 = self._apply_1d_axis_last(grp, m, dy, np.swapaxes(t1, -2, -1))
                if t2 is None:
                    continue
                t3 = self._apply_1d_axis_last(grp, m, dx, np.swapaxes(t2, -3, -1))
                if t3 is None:
                    continue
                # Move axes back: (..., ty, tz, tx) -> (..., tx, ty, tz)
                n_lead = len(lead)
                perm = [*range(n_lead), n_lead + 2, n_lead, n_lead + 1]
                out3 += grp.weights[m] * np.transpose(t3, perm)

        if (dx, dy, dz) == (0, 0, 0):
            c0, c1, c2 = self.expansion.tail_moments
            if c0 != 0.0:
                out3 += c0 * f3
            if c1 != 0.0 or c2 != 0.0:
                lap1 = self._apply_laplacian_3d_numpy(f3)
                if c1 != 0.0:
                    out3 += c1 * lap1
                if c2 != 0.0:
                    out3 += c2 * self._apply_laplacian_3d_numpy(lap1)

        return np.ascontiguousarray(out3.reshape(*lead, self.n_q), dtype=out_dt)

    def apply_stencil_27(
        self,
        f_stencil: Mapping[tuple[int, int, int], np.ndarray] | np.ndarray,
        *,
        backend: ApplyBackend = "auto",
    ) -> np.ndarray:
        """Evaluate the 27-box List 1 potential on the center target box.

        :arg f_stencil: Either a mapping ``offset -> f_box (q^3,)`` where
            ``offset = target_box - source_box`` in ``{-1, 0, 1}^3``, or an
            array of shape ``(3, 3, 3, q^3)`` indexed by
            ``(sx + 1, sy + 1, sz + 1)`` for ``source_offset = (sx, sy, sz)``
            relative to the target box.
        :arg backend: Execution backend (``"auto"``, ``"c"``, or ``"numpy"``).
        :returns: Target potential at the center box's ``q^3`` nodes.
        """
        if isinstance(f_stencil, Mapping):
            first = next(iter(f_stencil.values()), None)
            if first is None:
                return np.zeros(self.n_q, dtype=self.dtype)
            dt = np.result_type(
                *(np.asarray(v).dtype for v in f_stencil.values()), self.dtype
            )
            grid = np.zeros((3, 3, 3, self.n_q), dtype=dt)
            for off, vec in f_stencil.items():
                dx, dy, dz = int(off[0]), int(off[1]), int(off[2])
                if max(abs(dx), abs(dy), abs(dz)) > 1:
                    raise ValueError(f"offset out of range: {off!r}")
                # target_box = (1, 1, 1), source_box = (1 - dx, 1 - dy, 1 - dz)
                grid[1 - dx, 1 - dy, 1 - dz, :] = np.asarray(vec)
            return self.apply_grid(grid, periodic=False, backend=backend)[
                1, 1, 1, :
            ].copy()

        arr = np.asarray(f_stencil)
        if arr.shape != (3, 3, 3, self.n_q):
            raise ValueError(
                f"Expected f_stencil shape (3, 3, 3, {self.n_q}), got {arr.shape}"
            )
        return self.apply_grid(arr, periodic=False, backend=backend)[
            1, 1, 1, :
        ].copy()

    def reconstruct_block_matrix(
        self, delta: tuple[int, int, int]
    ) -> np.ndarray:
        """Materialize the dense ``(q^3, q^3)`` matrix for offset *delta*."""
        eye = np.eye(self.n_q, dtype=np.float64)
        return np.ascontiguousarray(self.apply_offset(delta, eye).T)

    def memory_report(self) -> SOGMemoryReport:
        """Return exact byte- and scalar-level storage vs dense List 1 tables."""
        itemsize = int(self.dtype.itemsize)
        dense_one = self.n_q * self.n_q * itemsize
        dense_26 = 26 * dense_one
        dense_27 = 27 * dense_one

        tail_bytes = int(self._d2_e.nbytes + self._d2_o.nbytes) + 3 * 8
        alpha_bytes = int(
            self.expansion.real_alphas.nbytes
            + self.expansion.complex_alphas.nbytes
        )
        total_bytes = (
            self._real_group.nbytes
            + self._complex_group.nbytes
            + alpha_bytes
            + tail_bytes
        )
        n_coupled = self._real_group.n_coupled + self._complex_group.n_coupled
        n_self_only = (
            self._real_group.n_self_only + self._complex_group.n_self_only
        )
        return SOGMemoryReport(
            quad_order=self.quad_order,
            n_q=self.n_q,
            n_terms=self.n_terms,
            n_real_terms=self._real_group.n_terms,
            n_complex_terms=self._complex_group.n_terms,
            n_coupled_terms=n_coupled,
            n_self_only_terms=n_self_only,
            sog_real_scalars=total_bytes // 8,
            sog_storage_scalars=total_bytes // itemsize,
            sog_total_bytes=total_bytes,
            dense_26_neighbors_bytes=dense_26,
            dense_all_27_bytes=dense_27,
            total_compression_ratio=dense_27 / max(total_bytes, 1),
        )

    def flop_report(self, *, input_is_complex: bool = False) -> SOGFlopReport:
        """Return exact counted real FLOPs per box for 3-stage grid apply.

        Counts every real multiply-add as 2 FLOPs and every complex
        multiply-add as 8 real FLOPs (real kernel on complex input = 4 real
        FLOPs per multiply-add).
        """
        q = self.quad_order
        q2 = q * q
        q3 = q2 * q
        q_ev = (q + 1) // 2
        q_od = q // 2
        q_half = q_od
        # Parity fold cost per 1D vector:
        # (q_ev^2 + q_od^2) FMAs + 4*q_half fold/unfold scalar adds/subs
        parity_fma = q_ev * q_ev + q_od * q_od
        parity_add = 4 * q_half

        def _group_flops(
            grp: _PackedTermGroup, mul_add_flops: int, add_flops: int
        ) -> int:
            acc = 0
            for m in range(grp.n_terms):
                # Self-axis parity block across q^2 lanes per axis
                axis_fma = q2 * parity_fma
                mode = int(grp.off_mode[m])
                if mode == 1:
                    r = int(grp.off_rank[m])
                    # Two off-box neighbors (+/-1), each (r*q + q*r) FMAs per lane
                    axis_fma += 2 * q2 * (2 * r * q)
                elif mode == 2:
                    axis_fma += 2 * q2 * q2
                # 3 axes (FMAs + fold/unfold adds) + final weight scale/accumulate
                acc += (
                    (3 * axis_fma + q3) * mul_add_flops
                    + (3 * q2 * parity_add) * add_flops
                )
            return acc

        real_fma_flops = 4 if input_is_complex else 2
        real_add_flops = 2 if input_is_complex else 1
        complex_fma_flops = 8
        complex_add_flops = 2

        real_flops = _group_flops(
            self._real_group, real_fma_flops, real_add_flops
        )
        complex_flops = _group_flops(
            self._complex_group, complex_fma_flops, complex_add_flops
        )

        # Tail correction: c0*f + c1*Delta(f) + c2*Delta^2(f)
        c0, c1, c2 = self.expansion.tail_moments
        tail_fma = 0
        tail_add = 0
        if c0 != 0.0:
            tail_fma += q3
        if c1 != 0.0 or c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        if c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        tail_flops = tail_fma * real_fma_flops + tail_add * real_add_flops

        total_flops = real_flops + complex_flops + tail_flops

        # Dense 27-box baseline in the same arithmetic type
        dense_fma_flops = (
            8
            if self.dtype == np.complex128
            else (4 if input_is_complex else 2)
        )
        dense_27_flops = 27 * self.n_q * self.n_q * dense_fma_flops

        return SOGFlopReport(
            quad_order=q,
            n_terms=self.n_terms,
            n_coupled_terms=(
                self._real_group.n_coupled + self._complex_group.n_coupled
            ),
            n_self_only_terms=(
                self._real_group.n_self_only + self._complex_group.n_self_only
            ),
            real_flops_per_box=real_flops + complex_flops,
            tail_flops_per_box=tail_flops,
            total_flops_per_box=total_flops,
            dense_27_flops_per_box=dense_27_flops,
            flops_speedup_vs_dense=dense_27_flops / max(total_flops, 1),
        )


def build_list1_sog_table(config: List1SOGConfig) -> List1SOGTable:
    """Build a separable Sum-of-Gaussians 3D List 1 table from *config*.

    :arg config: :class:`List1SOGConfig` specifying order, kernel, parameter,
        box extent, and accuracy tolerance.
    :returns: Ready-to-apply :class:`List1SOGTable`.
    """
    kind, p_val, dtype = _validate_kernel_and_param(config.kernel, config.param)
    q = int(config.quad_order)
    expansion = build_sog_kernel_expansion(
        kind,
        p_val,
        q,
        box_extent=config.box_extent,
        tol=config.tol,
    )
    svd_tol = 0.001 * float(config.tol)

    g0_r, gp_r = _build_1d_gaussian_matrices(q, expansion.real_alphas)
    real_group = _pack_term_group(
        q,
        expansion.real_weights,
        g0_r,
        gp_r,
        svd_tol=svd_tol,
        compress_offbox_svd=config.compress_offbox_svd,
    )

    g0_c, gp_c = _build_1d_gaussian_matrices(q, expansion.complex_alphas)
    complex_group = _pack_term_group(
        q,
        expansion.complex_weights,
        g0_c,
        gp_c,
        svd_tol=svd_tol,
        compress_offbox_svd=config.compress_offbox_svd,
    )

    d2 = _gl_second_derivative_1d(q)
    d2_e, d2_o = _centrosymmetric_parity_blocks(d2)

    return List1SOGTable(
        config=config,
        dtype=dtype,
        expansion=expansion,
        real_group=real_group,
        complex_group=complex_group,
        d2_e=d2_e,
        d2_o=d2_o,
    )

