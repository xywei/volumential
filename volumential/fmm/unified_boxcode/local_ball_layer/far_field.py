# SPDX-License-Identifier: MIT
"""Sparse surface-tree Chebyshev far-field bridge for local-ball layer solvers."""

from __future__ import annotations

import time
import types
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode._local_ball_kernels import (
    compile_cheb_grad_interp_c,
    compile_cheb_val_deriv_table_c,
)
from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_tab_c,
    compile_dense_gemm_c,
    compile_interpolate_tab_c,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    BoxPartition,
)
from volumential.fmm.unified_boxcode.solver import _cheb_to_gl_transfer_matrix
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    eval_free_space_kernel,
)


if TYPE_CHECKING:
    import pyopencl as cl

def _build_cheb_val_deriv_tables_c(
    partition: BoxPartition, q_ord: int
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Evaluate per-axis Chebyshev values ``T_k`` and derivatives ``dT_k/dx``."""
    n_pts = len(partition.pts_sorted)
    inv_hh = np.float64(2.0 / partition.h)
    one = np.float64(1.0)
    two = np.float64(2.0)
    zero = np.float64(0.0)
    fn = compile_cheb_val_deriv_table_c(q_ord, "float64")
    t_list: list[np.ndarray] = []
    dt_list: list[np.ndarray] = []
    for a in range(partition.dim):
        t_ax = np.empty((n_pts, q_ord), dtype=np.float64)
        dt_ax = np.empty((n_pts, q_ord), dtype=np.float64)
        c_ax = np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
        fn(
            partition.pts_axes[a],
            c_ax,
            partition.pt_box,
            inv_hh,
            one,
            two,
            zero,
            t_ax,
            dt_ax,
        )
        t_list.append(t_ax)
        dt_list.append(dt_ax)
    return tuple(t_list), tuple(dt_list)


def _interp_cheb_grad_c(
    partition: BoxPartition,
    mode_axes: tuple[np.ndarray, ...],
    u_modes: np.ndarray,
    val_tabs: tuple[np.ndarray, ...],
    deriv_tabs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Interpolate real Chebyshev modal potential and its spatial gradient."""
    dim = partition.dim
    n_pts = len(partition.pts_sorted)
    fn = compile_cheb_grad_interp_c(dim, "float64")
    u_c = np.ascontiguousarray(u_modes, dtype=np.float64)
    val = np.empty(n_pts, dtype=np.float64)
    gx = np.empty(n_pts, dtype=np.float64)
    gy = np.empty(n_pts, dtype=np.float64)
    zero = np.float64(0.0)
    v_r = Rows(val, offsets=partition.box_offsets)
    gx_r = Rows(gx, offsets=partition.box_offsets)
    gy_r = Rows(gy, offsets=partition.box_offsets)
    if dim == 2:
        fn(
            val_tabs[0],
            deriv_tabs[0],
            val_tabs[1],
            deriv_tabs[1],
            partition.box_pids,
            mode_axes[0],
            mode_axes[1],
            u_c,
            zero,
            v_r,
            gx_r,
            gy_r,
        )
        return val, (gx, gy)
    gz = np.empty(n_pts, dtype=np.float64)
    gz_r = Rows(gz, offsets=partition.box_offsets)
    fn(
        val_tabs[0],
        deriv_tabs[0],
        val_tabs[1],
        deriv_tabs[1],
        val_tabs[2],
        deriv_tabs[2],
        partition.box_pids,
        mode_axes[0],
        mode_axes[1],
        mode_axes[2],
        u_c,
        zero,
        v_r,
        gx_r,
        gy_r,
        gz_r,
    )
    return val, (gx, gy, gz)


class _SurfaceFarFieldBridgeBase:
    """Shared Chebyshev anterpolation, GEMM, and value/grad interpolation."""

    dim: int
    n_q_far: int
    m_c2g_t: np.ndarray
    m_g2c_t: np.ndarray
    mode_axes: tuple[np.ndarray, ...]
    val_tabs: tuple[np.ndarray, ...]
    deriv_tabs: tuple[np.ndarray, ...]

    def _anterp_real_channels(
        self, partition: BoxPartition, w_real_cols: np.ndarray
    ) -> np.ndarray:
        """Anterpolate ``(n_pts, n_ch)`` weights onto ``(n_ch, nb, n_q)``."""
        n_ch = w_real_cols.shape[1]
        nb = partition.n_boxes
        nq = self.n_q_far
        fn = compile_anterpolate_tab_c(self.dim, "float64")
        zero = np.float64(0.0)
        q_c = np.empty((n_ch, nb, nq), dtype=np.float64)
        for c in range(n_ch):
            w_rows = Rows(
                np.ascontiguousarray(w_real_cols[:, c], dtype=np.float64),
                offsets=partition.box_offsets,
            )
            if self.dim == 2:
                fn(
                    self.val_tabs[0],
                    self.val_tabs[1],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    zero,
                    q_c[c],
                )
            else:
                fn(
                    self.val_tabs[0],
                    self.val_tabs[1],
                    self.val_tabs[2],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    self.mode_axes[2],
                    zero,
                    q_c[c],
                )
        return q_c

    def _run_gemm_batch(self, arr: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
        """Apply ``(n_ch, nb, nq) @ mat_b`` via compiled dense GEMM."""
        n_ch, nb, nq = arr.shape
        flat_in = np.ascontiguousarray(arr.reshape(n_ch * nb, nq), dtype=np.float64)
        out = np.empty((n_ch * nb, mat_b.shape[1]), dtype=np.float64)
        compile_dense_gemm_c("float64")(flat_in, mat_b, out)
        return out.reshape(n_ch, nb, mat_b.shape[1])

    def evaluate_modes(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> np.ndarray:
        """Return far-field leaf Chebyshev modes of shape ``(n_ch, nb, n_q)``."""
        raise NotImplementedError

    def evaluate_values(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate scalar far-field potentials for 1D or 2D ``weights_sorted``."""
        t0 = time.perf_counter()
        is_1d = weights_sorted.ndim == 1
        u_c = self.evaluate_modes(partition, weights_sorted)
        n_ch = u_c.shape[0]
        n_pts = len(partition.pts_sorted)
        is_cplx = bool(np.iscomplexobj(u_c))
        fn = compile_interpolate_tab_c(self.dim, "float64")
        w_dummy = Rows(
            np.zeros(n_pts, dtype=np.float64), offsets=partition.box_offsets
        )
        kz = np.float64(0.0)

        def _interp_ch(u_real: np.ndarray) -> np.ndarray:
            out = np.empty((n_pts, n_ch), dtype=np.float64)
            for c in range(n_ch):
                p_col = np.empty(n_pts, dtype=np.float64)
                p_rows = Rows(p_col, offsets=partition.box_offsets)
                if self.dim == 2:
                    fn(
                        self.val_tabs[0],
                        self.val_tabs[1],
                        w_dummy,
                        partition.box_pids,
                        self.mode_axes[0],
                        self.mode_axes[1],
                        kz,
                        np.ascontiguousarray(u_real[c]),
                        p_rows,
                    )
                else:
                    fn(
                        self.val_tabs[0],
                        self.val_tabs[1],
                        self.val_tabs[2],
                        w_dummy,
                        partition.box_pids,
                        self.mode_axes[0],
                        self.mode_axes[1],
                        self.mode_axes[2],
                        kz,
                        np.ascontiguousarray(u_real[c]),
                        p_rows,
                    )
                out[:, c] = p_col
            return out

        p_re = _interp_ch(np.real(u_c))
        pot = (p_re + 1j * _interp_ch(np.imag(u_c))) if is_cplx else p_re
        if is_1d:
            pot = pot[:, 0]
        return np.ascontiguousarray(pot), (time.perf_counter() - t0) * 1e3

    def evaluate_values_and_grads(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Evaluate values ``(n_pts, n_ch)`` and gradients ``(n_pts, dim, n_ch)``."""
        t0 = time.perf_counter()
        u_c = self.evaluate_modes(partition, weights_sorted)
        n_ch = u_c.shape[0]
        n_pts = len(partition.pts_sorted)
        is_cplx = bool(np.iscomplexobj(u_c))
        dt_out = np.complex128 if is_cplx else np.float64
        vals = np.empty((n_pts, n_ch), dtype=dt_out)
        grads = np.empty((n_pts, self.dim, n_ch), dtype=dt_out)
        for c in range(n_ch):
            vr, gr = _interp_cheb_grad_c(
                partition,
                self.mode_axes,
                np.real(u_c[c]),
                self.val_tabs,
                self.deriv_tabs,
            )
            if is_cplx:
                vi, gi = _interp_cheb_grad_c(
                    partition,
                    self.mode_axes,
                    np.imag(u_c[c]),
                    self.val_tabs,
                    self.deriv_tabs,
                )
                vals[:, c] = vr + 1j * vi
                for a in range(self.dim):
                    grads[:, a, c] = gr[a] + 1j * gi[a]
            else:
                vals[:, c] = vr
                for a in range(self.dim):
                    grads[:, a, c] = gr[a]
        return vals, grads, (time.perf_counter() - t0) * 1e3


class SparseSurfaceFarFieldBridge(_SurfaceFarFieldBridgeBase):
    """Occupied-only sparse surface/curve far-field bridge to ``TaylorM2L``.

    Builds a pruned :class:`boxtree.tree.TreeOfBoxes` containing strictly the
    non-empty boundary leaf boxes and their ancestors, avoiding the
    :math:`O(2^{dL})` empty interior/exterior volume boxes on 2D curves and
    3D surfaces, and executes ``TaylorM2LFarFieldEngine.solve_batch`` on
    multi-RHS workloads.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        partition: BoxPartition,
        *,
        q_far: int,
        tol: float,
        kernel_type: KernelKind,
        param: float = 0.0,
    ) -> None:
        self.queue = queue
        self.dim = partition.dim
        self.level = partition.level
        self.q_far = int(q_far)
        self.n_q_far = int(q_far**self.dim)
        self.kernel_type = kernel_type
        self.is_complex_kernel = kernel_type == "helmholtz"

        width = partition.domain_width
        h = partition.h
        n_side = partition.n_side

        # Gather all occupied leaves and their ancestor keys up to level 0
        keys_set: set[tuple[int, tuple[int, ...]]] = set()
        for row in partition.box_ijk:
            t = tuple(int(v) for v in row)
            for lv in range(self.level, -1, -1):
                shift = self.level - lv
                keys_set.add((lv, tuple(v >> shift for v in t)))
        ordered_keys = sorted(keys_set)

        try:
            from boxtree import make_tree_of_boxes_root
            from sumpy.array_context import PyOpenCLArrayContext

            from volumential.fmm.taylor_m2l import (
                TaylorM2LConfig,
                TaylorM2LFarFieldEngine,
            )
            from volumential.mesh.tree import (
                _build_tob_from_keys,
                build_particle_tree_from_box_tree,
            )
        except ImportError as exc:
            raise ImportError(
                "Install volumential[gpu] (or volumential[inducer]) for "
                "OpenCL/boxtree support required by SparseSurfaceFarFieldBridge."
            ) from exc

        root_tob = make_tree_of_boxes_root(
            (
                np.zeros(self.dim, dtype=np.float64),
                np.full(self.dim, width, dtype=np.float64),
            )
        )
        tob = _build_tob_from_keys(
            root_tob, ordered_keys, width, np.zeros(self.dim, dtype=np.float64)
        )
        bt = types.SimpleNamespace(
            _tree=tob,
            coord_dtype=np.float64,
            root_extent=width,
            root_vertex=np.zeros(self.dim, dtype=np.float64),
        )
        gl_x, _ = leggauss(self.q_far)
        grids = np.meshgrid(*([gl_x] * self.dim), indexing="ij")
        ref_pts = 0.5 * h * np.stack([g.ravel() for g in grids], axis=-1)
        leaf_ids = np.asarray(tob.leaf_boxes, dtype=np.int64)
        leaf_centers_tob = np.asarray(
            tob.box_centers, dtype=np.float64
        )[:, leaf_ids].T
        q_pts = (leaf_centers_tob[:, None, :] + ref_pts[None, :, :]).reshape(
            -1, self.dim
        )

        actx = PyOpenCLArrayContext(queue)
        ptree = build_particle_tree_from_box_tree(actx, bt, q_pts)

        use_c = native_c_available()
        # In 3D Yukawa with small kappa*h (< 0.5), TaylorM2L's fixed
        # order table can under-resolve deep levels at tol=1e-6; tighten the
        # far-field tolerance by 10x so the requested accuracy is met.
        far_tol = (
            min(tol, 0.1 * tol)
            if (self.dim == 3 and kernel_type == "yukawa" and abs(param) * h < 0.5)
            else tol
        )
        t_cfg = TaylorM2LConfig(
            tol=far_tol,
            m2l_mode="auto",
            precision="fp64",
            kernel_type=kernel_type,
            kappa=param if kernel_type == "yukawa" else 0.0,
            helmholtz_k=param if kernel_type == "helmholtz" else 0.0,
            backend="loopty-c" if use_c else "opencl",
            use_native_c=use_c,
            pde_conforming=False,
        )
        self.engine = TaylorM2LFarFieldEngine(
            queue,
            ptree,
            quad_order=self.q_far,
            near_field_table=None,
            config=t_cfg,
            dtype=np.complex128 if self.is_complex_kernel else np.float64,
        )
        self.tree = self.engine.tree

        # Map partition boxes <-> TaylorM2L leaf boxes
        t_centers = np.asarray(
            to_host(queue, self.tree.box_centers), dtype=np.float64
        )
        if t_centers.ndim == 2 and t_centers.shape[0] == self.dim:
            t_centers = t_centers.T
        self.leaf_boxes = np.asarray(
            to_host(queue, self.engine.traversal.target_boxes), dtype=np.int32
        )
        leaf_centers = t_centers[self.leaf_boxes]
        leaf_ijk = np.clip(
            np.floor(leaf_centers / h).astype(np.int64), 0, n_side - 1
        )
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)],
            dtype=np.int64,
        )
        leaf_flat = leaf_ijk @ strides
        oct_flat = partition.box_ijk.astype(np.int64) @ strides
        oct_lookup = {int(f): i for i, f in enumerate(oct_flat)}
        self.leaf_to_oct = np.array(
            [oct_lookup[int(f)] for f in leaf_flat], dtype=np.int32
        )
        box_src_starts = np.asarray(
            to_host(queue, self.tree.box_source_starts), dtype=np.int64
        )
        self.leaf_src_starts = box_src_starts[self.leaf_boxes]
        self.n_vol_dofs = int(self.tree.nsources)
        self.all_dense_contig = bool(
            np.all(
                self.leaf_src_starts
                == np.arange(len(self.leaf_boxes)) * self.n_q_far
            )
        )

        # Build exact Chebyshev <-> GL leaf transfer matrix
        s0 = int(self.leaf_src_starts[0])
        c0 = leaf_centers[0]
        src_coords = np.column_stack(
            [
                np.asarray(to_host(queue, self.tree.sources[a]), dtype=np.float64)[
                    s0 : s0 + self.n_q_far
                ]
                for a in range(self.dim)
            ]
        )
        xi_gl = 2.0 * (src_coords - c0[None, :]) / h
        m_c2g, full_modes = _cheb_to_gl_transfer_matrix(
            xi_gl, self.dim, self.q_far
        )
        self.m_c2g_t = np.ascontiguousarray(m_c2g.T, dtype=np.float64)
        self.m_g2c_t = np.ascontiguousarray(m_c2g, dtype=np.float64)
        self.mode_axes = tuple(
            np.ascontiguousarray(full_modes[:, a], dtype=np.int32)
            for a in range(self.dim)
        )
        self.val_tabs, self.deriv_tabs = _build_cheb_val_deriv_tables_c(
            partition, self.q_far
        )

    def _eval_m2l_channels(
        self, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        """Evaluate ``TaylorM2L`` List-2+ far field for ``(n_ch, nb, n_q)``."""
        n_ch, nb, n_q = q_gl.shape
        n_t = len(self.leaf_boxes)
        src_batch = np.zeros((n_ch, self.n_vol_dofs), dtype=dtype)
        if self.all_dense_contig:
            src_batch.reshape(n_ch, n_t, n_q)[:] = q_gl[:, self.leaf_to_oct, :]
        else:
            for ti, oi in enumerate(self.leaf_to_oct):
                s0 = int(self.leaf_src_starts[ti])
                src_batch[:, s0 : s0 + n_q] = q_gl[:, oi, :]

        can_batch = n_ch > 1 and not (
            self.engine.m2l_mode == "monomial_exp"
            and self.engine.basis_kind == "legendre"
        )
        if not can_batch:
            ad = self.engine.traversal
            pots_list: list[np.ndarray] = []
            for ch in range(n_ch):
                src_arg: Any = src_batch[ch]
                mp, _ = self.engine.form_multipoles(
                    ad.level_start_source_box_nrs, ad.source_boxes, (src_arg,)
                )
                mp, _ = self.engine.coarsen_multipoles(
                    ad.level_start_source_parent_box_nrs,
                    ad.source_parent_boxes,
                    mp,
                )
                loc, _ = self.engine.multipole_to_local(
                    ad.level_start_target_or_target_parent_box_nrs,
                    ad.target_or_target_parent_boxes,
                    None,
                    None,
                    mp,
                )
                loc, _ = self.engine.refine_locals(
                    ad.level_start_target_or_target_parent_box_nrs,
                    ad.target_or_target_parent_boxes,
                    loc,
                )
                pot_tuple, _ = self.engine.eval_locals(
                    ad.level_start_target_box_nrs, ad.target_boxes, loc
                )
                pots_list.append(
                    np.asarray(to_host(self.queue, pot_tuple[0]), dtype=dtype)
                )
            pot_batch = np.stack(pots_list, axis=0)
        else:
            pot_batch = self.engine.solve_batch(
                src_batch,
                src_batch,
                rhs_axis=0,
                reorder_sources=False,
                reorder_potentials=False,
                exclude_list1=True,
            )

        u_gl = np.zeros((n_ch, nb, n_q), dtype=dtype)
        if self.all_dense_contig:
            u_gl[:, self.leaf_to_oct, :] = pot_batch.reshape(n_ch, n_t, n_q)
        else:
            for ti, oi in enumerate(self.leaf_to_oct):
                s0 = int(self.leaf_src_starts[ti])
                u_gl[:, oi, :] = pot_batch[:, s0 : s0 + n_q]
        return u_gl

    def evaluate_modes(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> np.ndarray:
        """Return far-field leaf Chebyshev modes of shape ``(n_ch, nb, n_q)``."""
        w_2d = (
            weights_sorted[:, None]
            if weights_sorted.ndim == 1
            else weights_sorted
        )
        is_cplx_w = bool(np.iscomplexobj(w_2d))
        w_re = np.ascontiguousarray(np.real(w_2d), dtype=np.float64)
        q_c_re = self._anterp_real_channels(partition, w_re)
        q_gl_re = self._run_gemm_batch(q_c_re, self.m_c2g_t)

        if self.is_complex_kernel:
            if is_cplx_w:
                w_im = np.ascontiguousarray(np.imag(w_2d), dtype=np.float64)
                q_gl_im = self._run_gemm_batch(
                    self._anterp_real_channels(partition, w_im), self.m_c2g_t
                )
                q_gl = q_gl_re + 1j * q_gl_im
            else:
                q_gl = q_gl_re.astype(np.complex128, copy=False)
            u_gl = self._eval_m2l_channels(q_gl, np.complex128)
            u_c_re = self._run_gemm_batch(
                np.ascontiguousarray(np.real(u_gl)), self.m_g2c_t
            )
            u_c_im = self._run_gemm_batch(
                np.ascontiguousarray(np.imag(u_gl)), self.m_g2c_t
            )
            return u_c_re + 1j * u_c_im

        u_gl_re = self._eval_m2l_channels(q_gl_re, np.float64)
        u_c_re = self._run_gemm_batch(u_gl_re, self.m_g2c_t)
        if not is_cplx_w:
            return u_c_re
        w_im = np.ascontiguousarray(np.imag(w_2d), dtype=np.float64)
        q_gl_im = self._run_gemm_batch(
            self._anterp_real_channels(partition, w_im), self.m_c2g_t
        )
        u_gl_im = self._eval_m2l_channels(q_gl_im, np.float64)
        u_c_im = self._run_gemm_batch(u_gl_im, self.m_g2c_t)
        return u_c_re + 1j * u_c_im


class _NativeCPUSurfaceFarFieldBridge(_SurfaceFarFieldBridgeBase):
    """Pure-CPU occupied-box List-2+ surface/curve bridge without OpenCL.

    Exposes the same ``evaluate_values`` and ``evaluate_values_and_grads``
    contract as :class:`SparseSurfaceFarFieldBridge` so
    :class:`LocalBallLayerSolver` operates at arbitrary tree depth ``level >= 2``
    with ``queue=None``.
    """

    def __init__(
        self,
        partition: BoxPartition,
        *,
        q_far: int,
        kernel_type: KernelKind,
        param: float = 0.0,
    ) -> None:
        self.dim = partition.dim
        self.level = partition.level
        self.q_far = int(q_far)
        self.n_q_far = int(q_far**self.dim)
        self.kernel_type: KernelKind = kernel_type
        self.param = float(param)
        self.is_complex_kernel = kernel_type == "helmholtz"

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
        self.val_tabs, self.deriv_tabs = _build_cheb_val_deriv_tables_c(
            partition, self.q_far
        )

    def evaluate_modes(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> np.ndarray:
        """Return far-field leaf Chebyshev modes of shape ``(n_ch, nb, n_q)``."""
        w_2d = (
            weights_sorted[:, None]
            if weights_sorted.ndim == 1
            else weights_sorted
        )
        n_ch = int(w_2d.shape[1])
        is_cplx_w = bool(np.iscomplexobj(w_2d))
        is_cplx_out = self.is_complex_kernel or is_cplx_w

        w_re = np.ascontiguousarray(np.real(w_2d), dtype=np.float64)
        q_gl_re = self._run_gemm_batch(
            self._anterp_real_channels(partition, w_re), self.m_c2g_t
        )
        if is_cplx_w:
            w_im = np.ascontiguousarray(np.imag(w_2d), dtype=np.float64)
            q_gl_im = self._run_gemm_batch(
                self._anterp_real_channels(partition, w_im), self.m_c2g_t
            )
            q_gl: np.ndarray = q_gl_re + 1j * q_gl_im
        else:
            q_gl = q_gl_re

        nb = partition.n_boxes
        nq = self.n_q_far
        dim = self.dim
        x_gl = (
            partition.box_centers[:, None, :]
            + (0.5 * partition.h) * self.xi_gl[None, :, :]
        )
        ijk = partition.box_ijk
        # Transpose q_gl to (nb, nq, n_ch) so each box uses one BLAS GEMM
        q_t = np.ascontiguousarray(np.moveaxis(q_gl, 0, -1))
        u_t = np.zeros(
            (nb, nq, n_ch), dtype=np.complex128 if is_cplx_out else np.float64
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
                param=self.param,
            )
            u_t[bt] = k_mat @ q_t[far_src].reshape(-1, n_ch)

        u_gl = np.ascontiguousarray(np.moveaxis(u_t, -1, 0))
        if is_cplx_out:
            u_c_re = self._run_gemm_batch(
                np.ascontiguousarray(np.real(u_gl)), self.m_g2c_t
            )
            u_c_im = self._run_gemm_batch(
                np.ascontiguousarray(np.imag(u_gl)), self.m_g2c_t
            )
            return u_c_re + 1j * u_c_im
        return self._run_gemm_batch(u_gl, self.m_g2c_t)

