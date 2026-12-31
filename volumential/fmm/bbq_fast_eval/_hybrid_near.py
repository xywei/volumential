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
    _get_bbq_fast_lib,
    _set_bbq_omp_threads,
)
from volumential.fmm.bbq_fast_eval._hybrid_setup import _HybridPrecomputeSetupBase
from volumential.fmm.fast_surface_bie._backend import _rc_pair
from volumential.fmm.fast_surface_bie.near_field import (
    _bind_dense_csr_stage,
    _bind_uv_csr_stages,
    _pack_uv_mode_csr,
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
        ke_cnt = np.zeros(1, dtype=np.int64)
        self._apply_row_rules(
            dens,
            dens * self.surface.quad_weights,
            out_r,
            out_i,
            ke_cnt,
            _get_bbq_fast_lib() if self.use_compiled else None,
            nt,
            include_self=False,
            sinh_csr=(
                self._stream_sinh_ptr,
                self._stream_sinh_tgt_loc,
                self._stream_sinh_src_pan,
                self._stream_sinh_u0,
                self._stream_sinh_v0,
                self._stream_sinh_del,
            ),
            mid_csr=(
                self._stream_mid_ptr,
                self._stream_mid_tgt_loc,
                self._stream_mid_src_pan,
            ),
            sm_csr=(
                self._stream_sm_ptr,
                self._stream_sm_tgt_loc,
                self._stream_sm_src_pan,
            ),
        )
        return int(ke_cnt[0])

    def _build_loopty_hybrid_views(self) -> None:
        """Build zero-copy Loopty CSR views for dense, UV, and ball-P2L stages."""
        n_p, n_b, is_c = (
            self.surface.n_panels,
            self.surface.n_b,
            self.spec.is_complex,
        )
        self._d_src_rows = _make_bbq_rows(self._d_ptr, self._d_src)
        self._d_id_rows = _make_bbq_rows(
            self._d_ptr, np.arange(self._d_src.size, dtype=np.int32)
        )
        self._bound_near_plans: dict[
            tuple[bool, bool, bool, bool, bool], tuple[Any, ...]
        ] = {}

        (
            self._n_uv_modes,
            self._uv_mode_src,
            self._uv_mode_id_rows,
            self._uv_ut_r,
            self._uv_ut_i,
        ) = _pack_uv_mode_csr(
            n_p,
            n_b,
            is_c,
            self._uv_ptr,
            self._uv_src,
            self._uv_rank,
            self._uv_u_off,
            self._uv_ur,
            self._uv_ui,
            make_rows_fn=_make_bbq_rows,
        )

        n_bp = int(np.sum(self._bp_nmodes)) if self._bp_nmodes.size > 0 else 0
        self._n_bp_rows = n_bp
        if n_bp > 0:
            bp_src = np.ascontiguousarray(
                np.repeat(self._bp_src, self._bp_nmodes), dtype=np.int32
            )
            bp_src.setflags(write=False)
            self._bp_row_src = bp_src
            loc_ptr = np.zeros(n_p + 1, dtype=np.int64)
            for i in range(n_p):
                loc_ptr[i + 1] = loc_ptr[i] + (
                    int(self._ball_max_modes[i])
                    if self._bp_ptr[i] < self._bp_ptr[i + 1]
                    else 0
                )
            n_loc = int(loc_ptr[-1])
            self._n_bp_loc = n_loc
            e_t_modes = np.empty((n_loc, n_b), dtype=np.float64)
            loc_lists: list[list[int]] = [[] for _ in range(n_loc)]
            rcur = 0
            for i in range(n_p):
                l0, l1 = int(loc_ptr[i]), int(loc_ptr[i + 1])
                if l1 > l0:
                    e0 = int(self._ball_e_off[i])
                    e_t_modes[l0:l1] = (
                        self._ball_e[e0 : e0 + n_b * (l1 - l0)]
                        .reshape(n_b, l1 - l0)
                        .T
                    )
                for k in range(int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])):
                    nm = int(self._bp_nmodes[k])
                    for m in range(nm):
                        loc_lists[l0 + m].append(rcur + m)
                    rcur += nm
            loc_r_ptr = np.zeros(n_loc + 1, dtype=np.int64)
            loc_r_vals = np.empty(n_bp, dtype=np.int32)
            rpos = 0
            for lid, lst in enumerate(loc_lists):
                loc_r_vals[rpos : rpos + len(lst)] = lst
                rpos += len(lst)
                loc_r_ptr[lid + 1] = rpos
            self._bp_e_t_modes = e_t_modes
            self._bp_l2p_loc_rows = _make_bbq_rows(
                loc_ptr, np.arange(n_loc, dtype=np.int32)
            )
            self._bp_loc_row_ids_rows = _make_bbq_rows(loc_r_ptr, loc_r_vals)
        else:
            self._n_bp_loc = 0
            self._bp_row_src, self._bp_e_t_modes = (
                np.empty(0, dtype=np.int32),
                np.empty((0, n_b), dtype=np.float64),
            )
            self._bp_l2p_loc_rows = self._bp_loc_row_ids_rows = None

    def _get_bound_near_plan(
        self, *, is_c: bool, par_p: bool, par_uv: bool, par_bp: bool, par_loc: bool
    ) -> tuple[Any, ...]:
        """Return cached zero-overhead bound Loopty near-field execution plan."""
        key = (bool(is_c), bool(par_p), bool(par_uv), bool(par_bp), bool(par_loc))
        plan = self._bound_near_plans.get(key)
        if plan is not None:
            return plan
        n_p, n_b, dt = (
            self.surface.n_panels,
            self.surface.n_b,
            ("<c16" if is_c else "<f8"),
        )
        x_re, y_re = (
            np.empty((n_p, n_b), dtype=np.float64),
            np.zeros((n_p, n_b), dtype=np.float64),
        )
        x_im = np.empty((n_p, n_b), dtype=np.float64) if is_c else None
        y_im = np.zeros((n_p, n_b), dtype=np.float64) if is_c else None
        stages: list[Any] = []
        if self._d_src.size > 0:
            stages.append(
                _bind_dense_csr_stage(
                    self._d_src_rows,
                    self._d_id_rows,
                    self._d_re.reshape(-1, n_b, n_b),
                    self._d_im.reshape(-1, n_b, n_b) if is_c else self._d_im,
                    x_re,
                    x_im,
                    y_re,
                    y_im,
                    is_cplx=is_c,
                    parallel=par_p,
                )
            )
        if self._n_uv_modes > 0:
            stages.extend(
                _bind_uv_csr_stages(
                    self._uv_mode_src,
                    self._uv_mode_id_rows,
                    self._uv_vr.reshape(self._n_uv_modes, n_b),
                    self._uv_vi.reshape(self._n_uv_modes, n_b)
                    if is_c
                    else self._uv_vi,
                    self._uv_ut_r,
                    self._uv_ut_i,
                    x_re,
                    x_im,
                    y_re,
                    y_im,
                    is_cplx=is_c,
                    par=par_p,
                    par_proj=par_uv,
                )
            )
        if self._n_bp_rows > 0:
            z_r = np.empty(self._n_bp_rows, dtype=np.float64)
            z_i = np.empty(self._n_bp_rows, dtype=np.float64) if is_c else None
            loc_r = np.empty(self._n_bp_loc, dtype=np.float64)
            loc_i = np.empty(self._n_bp_loc, dtype=np.float64) if is_c else None
            stages.append(
                _surface_bie_kernel("mode_v_proj", dt, parallel=par_bp).bind(
                    mode_src=self._bp_row_src,
                    **_rc_pair(
                        "v_modes",
                        self._bp_tr.reshape(self._n_bp_rows, n_b),
                        self._bp_ti.reshape(self._n_bp_rows, n_b)
                        if is_c
                        else self._bp_ti,
                        is_c,
                    ),
                    **_rc_pair("x", x_re, x_im, is_c),
                    **_rc_pair("z", z_r, z_i, is_c),
                )
            )
            stages.append(
                _bbq_kernel("bbq_bp_loc_reduce_csr", dt, parallel=par_loc).bind(
                    row_ids=self._bp_loc_row_ids_rows,
                    **_rc_pair("z_bp", z_r, z_i, is_c),
                    **_rc_pair("loc_flat", loc_r, loc_i, is_c),
                )
            )
            if is_c:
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
            else:
                stages.append(
                    _surface_bie_kernel(
                        "uv_modes_csr_accum", "<f8", parallel=par_p
                    ).bind(
                        mode_id=self._bp_l2p_loc_rows,
                        u_t_modes=self._bp_e_t_modes,
                        z=loc_r,
                        y=y_re,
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
        par_p, par_uv = (
            int(nt) != 1 and n_p >= 4,
            int(nt) != 1 and self._n_uv_modes >= 32,
        )
        par_bp, par_loc = (
            int(nt) != 1 and self._n_bp_rows >= 32,
            int(nt) != 1 and self._n_bp_loc >= 32,
        )
        if (par_p or par_uv or par_bp or par_loc) and int(nt) > 1:
            _set_bbq_omp_threads(int(nt))
        x_re, x_im, y_re, y_im, stages = self._get_bound_near_plan(
            is_c=is_c, par_p=par_p, par_uv=par_uv, par_bp=par_bp, par_loc=par_loc
        )
        np.copyto(x_re, xr.reshape(n_p, n_b))
        if is_c and xi is not None:
            np.copyto(x_im, xi.reshape(n_p, n_b))
        if self._d_src.size == 0:
            y_re.fill(0.0)
            if is_c:
                y_im.fill(0.0)
        for fn in stages:
            fn()
        np.copyto(yr.reshape(n_p, n_b), y_re)
        if is_c and yi is not None:
            np.copyto(yi.reshape(n_p, n_b), y_im)

    def _apply_near_numpy(self, vec: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for hybrid precomputed near-field apply."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c = self.spec.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_c else np.float64
        xp, yp = (
            vec.reshape(n_p, n_b).astype(dt, copy=False),
            np.zeros((n_p, n_b), dtype=dt),
        )
        op_c = self.spec.is_complex
        for i in range(n_p):
            for k in range(int(self._d_ptr[i]), int(self._d_ptr[i + 1])):
                blk = (self._d_re[k] + 1j * self._d_im[k]) if op_c else self._d_re[k]
                yp[i] += xp[self._d_src[k]] @ blk
            for k in range(int(self._uv_ptr[i]), int(self._uv_ptr[i + 1])):
                kr, uo, vo = (
                    int(self._uv_rank[k]),
                    int(self._uv_u_off[k]),
                    int(self._uv_v_off[k]),
                )
                u_f = (
                    self._uv_ur[uo : uo + n_b * kr]
                    + (1j * self._uv_ui[uo : uo + n_b * kr] if op_c else 0.0)
                ).reshape(n_b, kr)
                v_f = (
                    self._uv_vr[vo : vo + kr * n_b]
                    + (1j * self._uv_vi[vo : vo + kr * n_b] if op_c else 0.0)
                ).reshape(kr, n_b)
                yp[i] += u_f @ (v_f @ xp[self._uv_src[k]])
            bs, be = int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])
            if bs < be:
                mm = int(self._ball_max_modes[i])
                loc = np.zeros(mm, dtype=dt)
                for k in range(bs, be):
                    nm, off = int(self._bp_nmodes[k]), int(self._bp_t_off[k])
                    t_mat = (
                        self._bp_tr[off : off + nm * n_b]
                        + (1j * self._bp_ti[off : off + nm * n_b] if op_c else 0.0)
                    ).reshape(nm, n_b)
                    loc[:nm] += t_mat @ xp[self._bp_src[k]]
                e0 = int(self._ball_e_off[i])
                yp[i] += self._ball_e[e0 : e0 + n_b * mm].reshape(n_b, mm) @ loc
        return yp.reshape(n_p * n_b)
