# SPDX-License-Identifier: MIT
"""Near-field Loopty, streaming, and NumPy apply helpers for HybridPrecomputeBBQ."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm._bbq_kernels import (
    make_bbq_rows as _make_bbq_rows,
    native_c_bbq_kernel as _bbq_kernel,
)
from volumential.fmm._surface_bie_kernels import (
    native_c_surface_bie_kernel as _surface_bie_kernel,
)
from volumential.fmm.bbq_fast_eval._backend import (
    _f64p,
    _get_bbq_fast_lib,
    _i32p,
    _i64p,
    _loopty_bbq_smooth_rows_apply_c128,
    _loopty_bbq_smooth_rows_apply_f64,
    _set_bbq_omp_threads,
)
from volumential.fmm.bbq_fast_eval._hybrid_setup import _HybridPrecomputeSetupBase
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    eval_windowed_kernel,
)


class _HybridPrecomputeNearBase(_HybridPrecomputeSetupBase):
    """Compiled Loopty, streaming, and NumPy near-field apply helpers."""

    def _apply_streaming_near_add(
        self,
        dens: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        *,
        nt: int,
    ) -> int:
        """Add on-the-fly streaming overflow near pairs when memory-capped."""
        if self.n_streaming_near_pairs == 0:
            return 0
        surf = self.surface
        n_p, n_b, q = surf.n_panels, surf.n_b, surf.quad_order
        is_c = out_i is not None
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        ke_sinh = np.zeros(1, dtype=np.int64)
        ke_mid = np.zeros(1, dtype=np.int64)
        ke_sm = np.zeros(1, dtype=np.int64)
        sw = dens * surf.quad_weights
        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)

        def _upsample_mid(d_pan: np.ndarray) -> np.ndarray:
            grid = d_pan.reshape(n_p, q, q)
            tmp = np.matmul(self._mid_l1d[None, :, :], grid)
            out_u = np.matmul(tmp, self._mid_l1d.T[None, :, :])
            return out_u.reshape(n_p, self._m_mid) * self._mid_weights

        if not is_c and lib is not None:
            d_r = np.ascontiguousarray(dens, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            b_dl = float(bc.real)
            g_sl = float(gc.real)
            if self._stream_sinh_tgt_loc.size > 0:
                lib.bbq_touching_sinh_apply_f64(
                    n_p,
                    q,
                    self._n_sinh,
                    self._sinh_pw,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_dl,
                    g_sl,
                    _f64p(surf.gl_x),
                    _f64p(self._bary_w),
                    _f64p(self._gl_n),
                    _f64p(self._gw_n),
                    _i32p(self._stream_sinh_ptr),
                    _i32p(self._stream_sinh_tgt_loc),
                    _i32p(self._stream_sinh_src_pan),
                    _f64p(self._stream_sinh_u0),
                    _f64p(self._stream_sinh_v0),
                    _f64p(self._stream_sinh_del),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(out_r),
                    _i64p(ke_sinh),
                    nt,
                )
            if self._stream_mid_tgt_loc.size > 0:
                mid_sw = np.ascontiguousarray(
                    _upsample_mid(d_r).ravel(), dtype=np.float64
                )
                _loopty_bbq_smooth_rows_apply_f64(
                    n_p,
                    n_b,
                    self._m_mid,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_dl,
                    g_sl,
                    _i32p(self._stream_mid_ptr),
                    _i32p(self._stream_mid_tgt_loc),
                    _i32p(self._stream_mid_src_pan),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._mid_x),
                    _f64p(self._mid_y),
                    _f64p(self._mid_z),
                    _f64p(self._mid_nx),
                    _f64p(self._mid_ny),
                    _f64p(self._mid_nz),
                    _f64p(mid_sw),
                    _f64p(out_r),
                    _i64p(ke_mid),
                    nt,
                )
            if self._stream_sm_tgt_loc.size > 0:
                _loopty_bbq_smooth_rows_apply_f64(
                    n_p,
                    n_b,
                    n_b,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_dl,
                    g_sl,
                    _i32p(self._stream_sm_ptr),
                    _i32p(self._stream_sm_tgt_loc),
                    _i32p(self._stream_sm_src_pan),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(sw_r),
                    _f64p(out_r),
                    _i64p(ke_sm),
                    nt,
                )
            return int(ke_sinh[0] + ke_mid[0] + ke_sm[0])

        if is_c and lib is not None and self.spec.family == "helmholtz":
            assert out_i is not None
            d_c = np.ascontiguousarray(dens, dtype=np.complex128)
            d_r = np.ascontiguousarray(d_c.real, dtype=np.float64)
            d_i = np.ascontiguousarray(d_c.imag, dtype=np.float64)
            sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
            sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
            sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
            if self._stream_sinh_tgt_loc.size > 0:
                lib.bbq_touching_sinh_apply_c128(
                    n_p,
                    q,
                    self._n_sinh,
                    self._sinh_pw,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _f64p(surf.gl_x),
                    _f64p(self._bary_w),
                    _f64p(self._gl_n),
                    _f64p(self._gw_n),
                    _i32p(self._stream_sinh_ptr),
                    _i32p(self._stream_sinh_tgt_loc),
                    _i32p(self._stream_sinh_src_pan),
                    _f64p(self._stream_sinh_u0),
                    _f64p(self._stream_sinh_v0),
                    _f64p(self._stream_sinh_del),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(d_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    _i64p(ke_sinh),
                    nt,
                )
            if self._stream_mid_tgt_loc.size > 0:
                mid_sw = _upsample_mid(d_c).ravel()
                mid_sw_r = np.ascontiguousarray(np.real(mid_sw), dtype=np.float64)
                mid_sw_i = np.ascontiguousarray(np.imag(mid_sw), dtype=np.float64)
                _loopty_bbq_smooth_rows_apply_c128(
                    n_p,
                    n_b,
                    self._m_mid,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(self._stream_mid_ptr),
                    _i32p(self._stream_mid_tgt_loc),
                    _i32p(self._stream_mid_src_pan),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._mid_x),
                    _f64p(self._mid_y),
                    _f64p(self._mid_z),
                    _f64p(self._mid_nx),
                    _f64p(self._mid_ny),
                    _f64p(self._mid_nz),
                    _f64p(mid_sw_r),
                    _f64p(mid_sw_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    _i64p(ke_mid),
                    nt,
                )
            if self._stream_sm_tgt_loc.size > 0:
                _loopty_bbq_smooth_rows_apply_c128(
                    n_p,
                    n_b,
                    n_b,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(self._stream_sm_ptr),
                    _i32p(self._stream_sm_tgt_loc),
                    _i32p(self._stream_sm_src_pan),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(sw_r),
                    _f64p(sw_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    _i64p(ke_sm),
                    nt,
                )
            return int(ke_sinh[0] + ke_mid[0] + ke_sm[0])

        # Pure-NumPy streaming fallback
        from volumential.fmm.compressed_bbq import _eval_separable_sinh_row

        dt = np.complex128 if is_c else np.float64
        d_arr = dens.astype(dt, copy=False).reshape(n_p, n_b)
        sw_pan = sw.astype(dt, copy=False).reshape(n_p, n_b)
        mid_sw_pan = _upsample_mid(d_arr)
        b_v: Any = bc if is_c else float(bc.real)
        g_v: Any = gc if is_c else float(gc.real)
        tot_ke = 0
        for i in range(n_p):
            s0 = int(self._stream_sm_ptr[i])
            s1 = int(self._stream_sm_ptr[i + 1])
            for k in range(s0, s1):
                a = int(self._stream_sm_tgt_loc[k])
                j = int(self._stream_sm_src_pan[k])
                xa = surf.panel_nodes[i, a : a + 1]
                val = 0.0 + 0.0j if is_c else 0.0
                for coeff, lk in ((b_v, "double"), (g_v, "single")):
                    if abs(coeff) == 0.0:
                        continue
                    ks = BBQKernelSpec(
                        self.spec.family,
                        "double" if lk == "double" else "single",
                        self.spec.param,
                    )
                    kv = eval_windowed_kernel(
                        xa - surf.panel_nodes[j],
                        surf.panel_normals[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    val += coeff * np.dot(kv, sw_pan[j])
                tot_ke += n_b
                if is_c and out_i is not None:
                    out_r[i * n_b + a] += float(np.real(val))
                    out_i[i * n_b + a] += float(np.imag(val))
                else:
                    out_r[i * n_b + a] += float(np.real(val))
            for k in range(
                int(self._stream_mid_ptr[i]), int(self._stream_mid_ptr[i + 1])
            ):
                a = int(self._stream_mid_tgt_loc[k])
                j = int(self._stream_mid_src_pan[k])
                xa = surf.panel_nodes[i, a : a + 1]
                val = 0.0 + 0.0j if is_c else 0.0
                for coeff, lk in ((b_v, "double"), (g_v, "single")):
                    if abs(coeff) == 0.0:
                        continue
                    ks = BBQKernelSpec(
                        self.spec.family,
                        "double" if lk == "double" else "single",
                        self.spec.param,
                    )
                    kv = eval_windowed_kernel(
                        xa - self._mid_nodes[j],
                        self._mid_nrms[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    val += coeff * np.dot(kv, mid_sw_pan[j])
                tot_ke += self._m_mid
                if is_c and out_i is not None:
                    out_r[i * n_b + a] += float(np.real(val))
                    out_i[i * n_b + a] += float(np.imag(val))
                else:
                    out_r[i * n_b + a] += float(np.real(val))
            for k in range(
                int(self._stream_sinh_ptr[i]), int(self._stream_sinh_ptr[i + 1])
            ):
                a = int(self._stream_sinh_tgt_loc[k])
                j = int(self._stream_sinh_src_pan[k])
                y_mat = np.ascontiguousarray(surf.panel_nodes[j].reshape(q, q * 3))
                val = 0.0 + 0.0j if is_c else 0.0
                for coeff, lk in ((b_v, "double"), (g_v, "single")):
                    if abs(coeff) == 0.0:
                        continue
                    ks = BBQKernelSpec(
                        self.spec.family,
                        "double" if lk == "double" else "single",
                        self.spec.param,
                    )
                    rv, nq_used, _ = _eval_separable_sinh_row(
                        surf.panel_nodes[i, a],
                        y_mat,
                        surf.gl_x,
                        float(self._stream_sinh_u0[k]),
                        float(self._stream_sinh_v0[k]),
                        float(self._stream_sinh_del[k]),
                        ks,
                        part="full",
                        n_pts=self._n_sinh,
                        panel_width=self._sinh_pw,
                    )
                    val += coeff * np.dot(rv, d_arr[j])
                    tot_ke += int(nq_used)
                if is_c and out_i is not None:
                    out_r[i * n_b + a] += float(np.real(val))
                    out_i[i * n_b + a] += float(np.imag(val))
                else:
                    out_r[i * n_b + a] += float(np.real(val))
        return tot_ke

    def _build_loopty_hybrid_views(self) -> None:
        """Build zero-copy Loopty CSR views for dense, UV, and ball-P2L stages."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c = self.spec.is_complex

        # 1. Dense CSR views (zero copy; _d_re/_d_im already stored transposed)
        self._d_src_rows = _make_bbq_rows(self._d_ptr, self._d_src)
        self._d_id_rows = _make_bbq_rows(
            self._d_ptr, np.arange(self._d_src.size, dtype=np.int32)
        )
        self._bound_near_plans: dict[
            tuple[bool, bool, bool, bool, bool], tuple[Any, ...]
        ] = {}

        # 2. Low-rank UV mode views (transpose U to unit-stride (r, n_b))
        n_uv_modes = int(np.sum(self._uv_rank)) if self._uv_rank.size > 0 else 0
        self._n_uv_modes = n_uv_modes
        if n_uv_modes > 0:
            uv_mode_src = np.ascontiguousarray(
                np.repeat(self._uv_src, self._uv_rank), dtype=np.int32
            )
            uv_mode_src.setflags(write=False)
            self._uv_mode_src = uv_mode_src
            uv_ut_r = np.empty((n_uv_modes, n_b), dtype=np.float64)
            uv_ut_i = (
                np.empty((n_uv_modes, n_b), dtype=np.float64)
                if is_c
                else np.empty(0, dtype=np.float64)
            )
            uv_m_ptr = np.zeros(n_p + 1, dtype=np.int64)
            pos = 0
            for i in range(n_p):
                us, ue = int(self._uv_ptr[i]), int(self._uv_ptr[i + 1])
                for k in range(us, ue):
                    r = int(self._uv_rank[k])
                    u0 = int(self._uv_u_off[k])
                    uv_ut_r[pos : pos + r] = self._uv_ur[u0 : u0 + n_b * r].reshape(
                        n_b, r
                    ).T
                    if is_c:
                        uv_ut_i[pos : pos + r] = self._uv_ui[
                            u0 : u0 + n_b * r
                        ].reshape(n_b, r).T
                    pos += r
                uv_m_ptr[i + 1] = pos
            self._uv_ut_r = uv_ut_r
            self._uv_ut_i = uv_ut_i
            self._uv_mode_id_rows = _make_bbq_rows(
                uv_m_ptr, np.arange(n_uv_modes, dtype=np.int32)
            )
        else:
            self._uv_mode_src = np.empty(0, dtype=np.int32)
            self._uv_ut_r = np.empty((0, n_b), dtype=np.float64)
            self._uv_ut_i = np.empty((0, n_b), dtype=np.float64)
            self._uv_mode_id_rows = None

        # 3. Shared-ball P2L -> L2P CSR views
        n_bp_rows = (
            int(np.sum(self._bp_nmodes)) if self._bp_nmodes.size > 0 else 0
        )
        self._n_bp_rows = n_bp_rows
        if n_bp_rows > 0:
            bp_row_src = np.ascontiguousarray(
                np.repeat(self._bp_src, self._bp_nmodes), dtype=np.int32
            )
            bp_row_src.setflags(write=False)
            self._bp_row_src = bp_row_src
            loc_panel_ptr = np.zeros(n_p + 1, dtype=np.int64)
            for i in range(n_p):
                bs, be = int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])
                mm = int(self._ball_max_modes[i]) if bs < be else 0
                loc_panel_ptr[i + 1] = loc_panel_ptr[i] + mm
            n_loc_tot = int(loc_panel_ptr[-1])
            self._n_bp_loc = n_loc_tot
            e_t_modes = np.empty((n_loc_tot, n_b), dtype=np.float64)
            loc_row_lists: list[list[int]] = [[] for _ in range(n_loc_tot)]
            row_cursor = 0
            for i in range(n_p):
                bs, be = int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])
                l0 = int(loc_panel_ptr[i])
                l1 = int(loc_panel_ptr[i + 1])
                mm = l1 - l0
                if mm > 0:
                    e0 = int(self._ball_e_off[i])
                    e_t_modes[l0:l1] = self._ball_e[e0 : e0 + n_b * mm].reshape(
                        n_b, mm
                    ).T
                for k in range(bs, be):
                    nm = int(self._bp_nmodes[k])
                    for m in range(nm):
                        loc_row_lists[l0 + m].append(row_cursor + m)
                    row_cursor += nm
            loc_r_ptr = np.zeros(n_loc_tot + 1, dtype=np.int64)
            loc_r_vals = np.empty(n_bp_rows, dtype=np.int32)
            rpos = 0
            for lid in range(n_loc_tot):
                lst = loc_row_lists[lid]
                ln = len(lst)
                loc_r_vals[rpos : rpos + ln] = lst
                rpos += ln
                loc_r_ptr[lid + 1] = rpos
            self._bp_e_t_modes = e_t_modes
            self._bp_l2p_loc_rows = _make_bbq_rows(
                loc_panel_ptr, np.arange(n_loc_tot, dtype=np.int32)
            )
            self._bp_loc_row_ids_rows = _make_bbq_rows(loc_r_ptr, loc_r_vals)
        else:
            self._n_bp_loc = 0
            self._bp_row_src = np.empty(0, dtype=np.int32)
            self._bp_e_t_modes = np.empty((0, n_b), dtype=np.float64)
            self._bp_l2p_loc_rows = None
            self._bp_loc_row_ids_rows = None

    def _get_bound_near_plan(
        self,
        *,
        is_c: bool,
        par_p: bool,
        par_uv: bool,
        par_bp: bool,
        par_loc: bool,
    ) -> tuple[Any, ...]:
        """Return cached zero-overhead bound Loopty near-field execution plan."""
        key = (bool(is_c), bool(par_p), bool(par_uv), bool(par_bp), bool(par_loc))
        plan = self._bound_near_plans.get(key)
        if plan is not None:
            return plan
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        dt_str = "<c16" if is_c else "<f8"
        stages: list[Any] = []
        if not is_c:
            x_re = np.empty((n_p, n_b), dtype=np.float64)
            y_re = np.zeros((n_p, n_b), dtype=np.float64)
            if self._d_src.size > 0:
                stages.append(
                    _surface_bie_kernel(
                        "dense_csr_apply", dt_str, parallel=par_p
                    ).bind(
                        blk_src=self._d_src_rows,
                        blk_id=self._d_id_rows,
                        blocks_t=self._d_re.reshape(-1, n_b, n_b),
                        x=x_re,
                        y=y_re,
                    )
                )
            if self._n_uv_modes > 0:
                z_r = np.empty(self._n_uv_modes, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", dt_str, parallel=par_uv).bind(
                        mode_src=self._uv_mode_src,
                        v_modes=self._uv_vr.reshape(self._n_uv_modes, n_b),
                        x=x_re,
                        z=z_r,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "uv_modes_csr_accum", dt_str, parallel=par_p
                    ).bind(
                        mode_id=self._uv_mode_id_rows,
                        u_t_modes=self._uv_ut_r,
                        z=z_r,
                        y=y_re,
                    )
                )
            if self._n_bp_rows > 0:
                z_bp = np.empty(self._n_bp_rows, dtype=np.float64)
                loc_flat = np.empty(self._n_bp_loc, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", dt_str, parallel=par_bp).bind(
                        mode_src=self._bp_row_src,
                        v_modes=self._bp_tr.reshape(self._n_bp_rows, n_b),
                        x=x_re,
                        z=z_bp,
                    )
                )
                stages.append(
                    _bbq_kernel(
                        "bbq_bp_loc_reduce_csr", dt_str, parallel=par_loc
                    ).bind(
                        row_ids=self._bp_loc_row_ids_rows,
                        z_bp=z_bp,
                        loc_flat=loc_flat,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "uv_modes_csr_accum", "<f8", parallel=par_p
                    ).bind(
                        mode_id=self._bp_l2p_loc_rows,
                        u_t_modes=self._bp_e_t_modes,
                        z=loc_flat,
                        y=y_re,
                    )
                )
            plan = (x_re, None, y_re, None, tuple(stages))
        else:
            x_re = np.empty((n_p, n_b), dtype=np.float64)
            x_im = np.empty((n_p, n_b), dtype=np.float64)
            y_re = np.zeros((n_p, n_b), dtype=np.float64)
            y_im = np.zeros((n_p, n_b), dtype=np.float64)
            if self._d_src.size > 0:
                stages.append(
                    _surface_bie_kernel(
                        "dense_csr_apply", dt_str, parallel=par_p
                    ).bind(
                        blk_src=self._d_src_rows,
                        blk_id=self._d_id_rows,
                        blocks_t_re=self._d_re.reshape(-1, n_b, n_b),
                        blocks_t_im=self._d_im.reshape(-1, n_b, n_b),
                        x_re=x_re,
                        x_im=x_im,
                        y_re=y_re,
                        y_im=y_im,
                    )
                )
            if self._n_uv_modes > 0:
                z_r = np.empty(self._n_uv_modes, dtype=np.float64)
                z_i = np.empty(self._n_uv_modes, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", dt_str, parallel=par_uv).bind(
                        mode_src=self._uv_mode_src,
                        v_modes_re=self._uv_vr.reshape(self._n_uv_modes, n_b),
                        v_modes_im=self._uv_vi.reshape(self._n_uv_modes, n_b),
                        x_re=x_re,
                        x_im=x_im,
                        z_re=z_r,
                        z_im=z_i,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "uv_modes_csr_accum", dt_str, parallel=par_p
                    ).bind(
                        mode_id=self._uv_mode_id_rows,
                        u_t_modes_re=self._uv_ut_r,
                        u_t_modes_im=self._uv_ut_i,
                        z_re=z_r,
                        z_im=z_i,
                        y_re=y_re,
                        y_im=y_im,
                    )
                )
            if self._n_bp_rows > 0:
                z_bp_r = np.empty(self._n_bp_rows, dtype=np.float64)
                z_bp_i = np.empty(self._n_bp_rows, dtype=np.float64)
                loc_r = np.empty(self._n_bp_loc, dtype=np.float64)
                loc_i = np.empty(self._n_bp_loc, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", dt_str, parallel=par_bp).bind(
                        mode_src=self._bp_row_src,
                        v_modes_re=self._bp_tr.reshape(self._n_bp_rows, n_b),
                        v_modes_im=self._bp_ti.reshape(self._n_bp_rows, n_b),
                        x_re=x_re,
                        x_im=x_im,
                        z_re=z_bp_r,
                        z_im=z_bp_i,
                    )
                )
                stages.append(
                    _bbq_kernel(
                        "bbq_bp_loc_reduce_csr", dt_str, parallel=par_loc
                    ).bind(
                        row_ids=self._bp_loc_row_ids_rows,
                        z_bp_re=z_bp_r,
                        z_bp_im=z_bp_i,
                        loc_flat_re=loc_r,
                        loc_flat_im=loc_i,
                    )
                )
                stages.append(
                    _bbq_kernel(
                        "bbq_real_e_complex_l2p_csr", "<f8", parallel=par_p
                    ).bind(
                        loc_id=self._bp_l2p_loc_rows,
                        e_t_modes=self._bp_e_t_modes,
                        loc_re=loc_r,
                        loc_im=loc_i,
                        y_re=y_re,
                        y_im=y_im,
                    )
                )
            plan = (x_re, x_im, y_re, y_im, tuple(stages))
        self._bound_near_plans[key] = plan
        return plan

    def _apply_near_loopty(
        self,
        xr: np.ndarray,
        xi: np.ndarray | None,
        yr: np.ndarray,
        yi: np.ndarray | None,
        nt: int,
    ) -> None:
        """Apply packed dense + UV + shared-ball near blocks via Loopty."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c = xi is not None and yi is not None
        par_p = int(nt) != 1 and n_p >= 4
        par_uv = int(nt) != 1 and self._n_uv_modes >= 32
        par_bp = int(nt) != 1 and self._n_bp_rows >= 32
        par_loc = int(nt) != 1 and self._n_bp_loc >= 32
        if (par_p or par_uv or par_bp or par_loc) and int(nt) > 1:
            _set_bbq_omp_threads(int(nt))

        x_re, x_im, y_re, y_im, stages = self._get_bound_near_plan(
            is_c=is_c,
            par_p=par_p,
            par_uv=par_uv,
            par_bp=par_bp,
            par_loc=par_loc,
        )
        np.copyto(x_re, xr.reshape(n_p, n_b))
        if is_c:
            assert xi is not None and yi is not None
            np.copyto(x_im, xi.reshape(n_p, n_b))
        if self._d_src.size == 0:
            y_re.fill(0.0)
            if is_c:
                y_im.fill(0.0)
        for fn in stages:
            fn()
        np.copyto(yr.reshape(n_p, n_b), y_re)
        if is_c:
            assert yi is not None
            np.copyto(yi.reshape(n_p, n_b), y_im)

    def _apply_near_numpy(self, vec: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for hybrid precomputed near-field apply."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c = self.spec.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_c else np.float64
        xp = vec.reshape(n_p, n_b).astype(dt, copy=False)
        yp = np.zeros((n_p, n_b), dtype=dt)
        for i in range(n_p):
            ds, de = int(self._d_ptr[i]), int(self._d_ptr[i + 1])
            for k in range(ds, de):
                j = int(self._d_src[k])
                blk = (
                    self._d_re[k] + 1j * self._d_im[k]
                    if self.spec.is_complex
                    else self._d_re[k]
                )
                yp[i] += xp[j] @ blk
            us, ue = int(self._uv_ptr[i]), int(self._uv_ptr[i + 1])
            for k in range(us, ue):
                j = int(self._uv_src[k])
                kr = int(self._uv_rank[k])
                uo = int(self._uv_u_off[k])
                vo = int(self._uv_v_off[k])
                ur = self._uv_ur[uo : uo + n_b * kr].reshape(n_b, kr)
                vr = self._uv_vr[vo : vo + kr * n_b].reshape(kr, n_b)
                if self.spec.is_complex:
                    u_f = ur + 1j * self._uv_ui[uo : uo + n_b * kr].reshape(n_b, kr)
                    v_f = vr + 1j * self._uv_vi[vo : vo + kr * n_b].reshape(kr, n_b)
                else:
                    u_f, v_f = ur, vr
                yp[i] += u_f @ (v_f @ xp[j])
            bs, be = int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])
            if bs < be:
                mm = int(self._ball_max_modes[i])
                loc = np.zeros(mm, dtype=dt)
                for k in range(bs, be):
                    j = int(self._bp_src[k])
                    nm = int(self._bp_nmodes[k])
                    off = int(self._bp_t_off[k])
                    tr = self._bp_tr[off : off + nm * n_b].reshape(nm, n_b)
                    t_mat = (
                        tr + 1j * self._bp_ti[off : off + nm * n_b].reshape(nm, n_b)
                        if self.spec.is_complex
                        else tr
                    )
                    loc[:nm] += t_mat @ xp[j]
                e_off = int(self._ball_e_off[i])
                e_mat = self._ball_e[e_off : e_off + n_b * mm].reshape(n_b, mm)
                yp[i] += e_mat @ loc
        return yp.reshape(n_p * n_b)
