# SPDX-License-Identifier: MIT
"""Pure-CPU native far-field bridge without OpenCL or boxtree."""

from __future__ import annotations

import time

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss

from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_tab_c,
    compile_dense_gemm_c,
    compile_interpolate_tab_c,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    BoxPartition,
    build_cheb_tables_c,
)
from volumential.fmm.unified_boxcode.solver._config import (
    UnifiedBoxCodeConfig,
    _cheb_to_gl_transfer_matrix,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    eval_free_space_kernel,
)


class _NativeCPUFarFieldBridge:
    """Pure-CPU Loopty-C List-2+ far-field bridge without OpenCL or boxtree."""

    def __init__(
        self,
        partition: BoxPartition,
        *,
        q_far: int,
        config: UnifiedBoxCodeConfig,
    ) -> None:
        self.dim = partition.dim
        self.level = partition.level
        self.q_far = int(q_far)
        self.n_q_far = int(self.q_far**self.dim)
        self.kernel_type: KernelKind = config.kernel_type
        self.kernel_param: float = config.kernel_param
        self.is_complex_kernel = self.kernel_type == "helmholtz"

        gl_x, _ = leggauss(self.q_far)
        grids = np.meshgrid(*([gl_x] * self.dim), indexing="ij")
        self.xi_gl = np.ascontiguousarray(
            np.stack([g.ravel() for g in grids], axis=-1), dtype=np.float64
        )
        m_c2g, full_modes = _cheb_to_gl_transfer_matrix(
            self.xi_gl, self.dim, self.q_far
        )
        self.m_c2g_t = np.ascontiguousarray(m_c2g.T, dtype=np.float64)
        self.m_g2c_t = np.ascontiguousarray(m_c2g, dtype=np.float64)
        self.mode_axes = tuple(
            np.ascontiguousarray(full_modes[:, a], dtype=np.int32)
            for a in range(self.dim)
        )

    def _run_anterp_far(
        self,
        partition: BoxPartition,
        w_real: np.ndarray,
        cheb_tables: tuple[np.ndarray, ...],
    ) -> np.ndarray:
        """Anterpolate real point weights to full ``q_far^d`` Chebyshev modes."""
        nb = partition.n_boxes
        nq = self.n_q_far
        dim = self.dim
        knl = compile_anterpolate_tab_c(dim, np.dtype(np.float64))
        q_c = np.empty((nb, nq), dtype=np.float64)
        w_rows = Rows(
            np.ascontiguousarray(w_real, dtype=np.float64),
            offsets=partition.box_offsets,
        )
        zero = np.float64(0.0)
        if dim == 1:
            knl(
                cheb_tables[0],
                w_rows,
                partition.box_pids,
                self.mode_axes[0],
                zero,
                q_c,
            )
        elif dim == 2:
            knl(
                cheb_tables[0],
                cheb_tables[1],
                w_rows,
                partition.box_pids,
                self.mode_axes[0],
                self.mode_axes[1],
                zero,
                q_c,
            )
        else:
            knl(
                cheb_tables[0],
                cheb_tables[1],
                cheb_tables[2],
                w_rows,
                partition.box_pids,
                self.mode_axes[0],
                self.mode_axes[1],
                self.mode_axes[2],
                zero,
                q_c,
            )
        return q_c

    def _run_interp_far(
        self,
        partition: BoxPartition,
        u_c: np.ndarray,
        cheb_tables: tuple[np.ndarray, ...],
    ) -> np.ndarray:
        """Interpolate full ``q_far^d`` Chebyshev far-field potentials to points."""
        dim = self.dim
        n_pts = len(partition.pts_sorted)
        knl = compile_interpolate_tab_c(dim, np.dtype(np.float64))
        pot = np.empty(n_pts, dtype=np.float64)
        p_rows = Rows(pot, offsets=partition.box_offsets)
        w_zero = Rows(
            np.zeros(n_pts, dtype=np.float64), offsets=partition.box_offsets
        )
        kz = np.float64(0.0)
        u_contig = np.ascontiguousarray(u_c, dtype=np.float64)
        if dim == 1:
            knl(
                cheb_tables[0],
                w_zero,
                partition.box_pids,
                self.mode_axes[0],
                kz,
                u_contig,
                p_rows,
            )
        elif dim == 2:
            knl(
                cheb_tables[0],
                cheb_tables[1],
                w_zero,
                partition.box_pids,
                self.mode_axes[0],
                self.mode_axes[1],
                kz,
                u_contig,
                p_rows,
            )
        else:
            knl(
                cheb_tables[0],
                cheb_tables[1],
                cheb_tables[2],
                w_zero,
                partition.box_pids,
                self.mode_axes[0],
                self.mode_axes[1],
                self.mode_axes[2],
                kz,
                u_contig,
                p_rows,
            )
        return pot

    def _run_gemm(self, mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
        """Apply transfer GEMM via Loopty-C."""
        knl = compile_dense_gemm_c(np.dtype(np.float64))
        out = np.empty((mat_a.shape[0], mat_b.shape[1]), dtype=np.float64)
        knl(
            np.ascontiguousarray(mat_a, dtype=np.float64),
            np.ascontiguousarray(mat_b, dtype=np.float64),
            out,
        )
        return out

    def evaluate(
        self, partition: BoxPartition, w_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate exact List-2+ far field on *partition* purely on CPU."""
        t0 = time.perf_counter()
        is_1d = w_sorted.ndim == 1
        w_2d = w_sorted[:, None] if is_1d else w_sorted
        n_rhs = int(w_2d.shape[1])
        is_cplx_w = bool(np.iscomplexobj(w_2d))
        is_cplx_out = self.is_complex_kernel or is_cplx_w
        cheb_tabs = build_cheb_tables_c(partition, self.q_far)

        nb = partition.n_boxes
        nq = self.n_q_far
        dim = self.dim
        q_gl = np.empty(
            (nb, nq, n_rhs),
            dtype=np.complex128 if is_cplx_w else np.float64,
        )
        for r in range(n_rhs):
            w_re = np.ascontiguousarray(np.real(w_2d[:, r]), dtype=np.float64)
            q_re_r = self._run_gemm(
                self._run_anterp_far(partition, w_re, cheb_tabs), self.m_c2g_t
            )
            if is_cplx_w:
                w_im = np.ascontiguousarray(np.imag(w_2d[:, r]), dtype=np.float64)
                q_im_r = self._run_gemm(
                    self._run_anterp_far(partition, w_im, cheb_tabs), self.m_c2g_t
                )
                q_gl[:, :, r] = q_re_r + 1j * q_im_r
            else:
                q_gl[:, :, r] = q_re_r

        x_gl = (
            partition.box_centers[:, None, :]
            + (0.5 * partition.h) * self.xi_gl[None, :, :]
        )
        ijk = partition.box_ijk
        u_gl = np.zeros(
            (nb, nq, n_rhs), dtype=np.complex128 if is_cplx_out else np.float64
        )

        for bt in range(nb):
            far_src = np.flatnonzero(
                np.max(np.abs(ijk - ijk[bt]), axis=1) >= 2
            )
            if far_src.size == 0:
                continue
            src_pts = x_gl[far_src].reshape(-1, dim)
            diff = x_gl[bt][:, None, :] - src_pts[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            k_mat = eval_free_space_kernel(
                dist,
                dim=dim,
                kernel_type=self.kernel_type,
                param=self.kernel_param,
            )
            u_gl[bt] = k_mat @ q_gl[far_src].reshape(-1, n_rhs)

        n_pts = len(partition.pts_sorted)
        pot_out = np.empty(
            (n_pts, n_rhs), dtype=np.complex128 if is_cplx_out else np.float64
        )
        for r in range(n_rhs):
            if is_cplx_out:
                u_c_re = self._run_gemm(
                    np.ascontiguousarray(np.real(u_gl[:, :, r]), dtype=np.float64),
                    self.m_g2c_t,
                )
                u_c_im = self._run_gemm(
                    np.ascontiguousarray(np.imag(u_gl[:, :, r]), dtype=np.float64),
                    self.m_g2c_t,
                )
                pot_out[:, r] = self._run_interp_far(
                    partition, u_c_re, cheb_tabs
                ) + 1j * self._run_interp_far(partition, u_c_im, cheb_tabs)
            else:
                u_c = self._run_gemm(
                    np.ascontiguousarray(u_gl[:, :, r], dtype=np.float64),
                    self.m_g2c_t,
                )
                pot_out[:, r] = self._run_interp_far(partition, u_c, cheb_tabs)

        pot_far = pot_out[:, 0] if is_1d else pot_out
        return np.ascontiguousarray(pot_far), (time.perf_counter() - t0) * 1e3
