# SPDX-License-Identifier: MIT
"""Sparse surface-tree Chebyshev far-field bridge for local-ball layer solvers."""

from __future__ import annotations

import time
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode import _local_ball_kernels as _lbk
from volumential.fmm.unified_boxcode.proxy_list1 import (
    BoxPartition,
    _run_anterp_modes,
    _run_gemm_dense,
    _run_interp_modes,
    build_box_partition,
)
from volumential.fmm.unified_boxcode.solver import _cheb_to_gl_transfer_matrix
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    eval_free_space_kernel,
)


if TYPE_CHECKING:
    import pyopencl as cl


def _apply_cplx_real(
    arr: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Apply real-input *fn* to real or complex *arr* by splitting components."""
    out = fn(np.ascontiguousarray(np.real(arr), np.float64))
    if not np.iscomplexobj(arr):
        return out
    return out + 1j * fn(np.ascontiguousarray(np.imag(arr), np.float64))


def _shifted_box_partition(
    pts: np.ndarray, level: int
) -> tuple[np.ndarray, float, BoxPartition]:
    """Shift *pts* into ``[0, width]^dim`` with 4% padding and partition."""
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    width = max(float(np.max(hi - lo)) * 1.04, 1e-6)
    pts_s = np.ascontiguousarray(pts - (0.5 * (lo + hi) - 0.5 * width)[None])
    part = build_box_partition(
        pts_s, level=level, domain_lo=np.zeros(pts.shape[1]), domain_width=width
    )
    return pts_s, width, part


def _build_cheb_val_deriv_tables_c(
    partition: BoxPartition, q_ord: int
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Evaluate per-axis Chebyshev values ``T_k`` and derivatives ``dT_k/dx``."""
    n_pts, inv_hh = len(partition.pts_sorted), np.float64(2.0 / partition.h)
    fn = _lbk.compile_cheb_val_deriv_table_c(q_ord, "float64")
    ts, dts = [], []
    for a in range(partition.dim):
        t_ax, dt_ax = np.empty((n_pts, q_ord)), np.empty((n_pts, q_ord))
        fn(
            partition.pts_axes[a],
            np.ascontiguousarray(partition.box_centers[:, a], np.float64),
            partition.pt_box, inv_hh, np.float64(1.0), np.float64(2.0),
            np.float64(0.0), t_ax, dt_ax,
        )
        ts.append(t_ax)
        dts.append(dt_ax)
    return tuple(ts), tuple(dts)


def _interp_cheb_grad_c(
    partition: BoxPartition, mode_axes: tuple[np.ndarray, ...], u_modes: np.ndarray,
    val_tabs: tuple[np.ndarray, ...], deriv_tabs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Interpolate real Chebyshev modal potential and its spatial gradient."""
    dim, n_pts = partition.dim, len(partition.pts_sorted)
    vg = np.empty((n_pts, dim + 1))
    _lbk.compile_cheb_grad_interp_c(dim, "float64")(
        np.ascontiguousarray(np.stack(val_tabs), np.float64),
        np.ascontiguousarray(np.stack(deriv_tabs), np.float64),
        partition.pt_box,
        np.ascontiguousarray(np.stack(mode_axes), np.int32),
        np.ascontiguousarray(u_modes, np.float64), np.float64(0.0), vg,
    )
    return vg[:, 0], tuple(vg[:, a + 1] for a in range(dim))


class _SurfaceFarFieldBridgeBase:
    """Shared Chebyshev anterpolation, GEMM, and value/grad interpolation."""

    def __init__(
        self, partition: BoxPartition, q_far: int, kernel_type: KernelKind,
        xi_gl: np.ndarray,
    ) -> None:
        self.dim, self.level = partition.dim, partition.level
        self.q_far, self.n_q_far = int(q_far), int(q_far**partition.dim)
        self.kernel_type: KernelKind = kernel_type
        self.is_complex_kernel = kernel_type == "helmholtz"
        m_c2g, modes = _cheb_to_gl_transfer_matrix(xi_gl, self.dim, self.q_far)
        self.m_c2g_t, self.m_g2c_t = (
            np.ascontiguousarray(m_c2g.T, np.float64),
            np.ascontiguousarray(m_c2g, np.float64),
        )
        self.mode_axes = tuple(
            np.ascontiguousarray(modes[:, a], np.int32) for a in range(self.dim)
        )
        self.val_tabs, self.deriv_tabs = _build_cheb_val_deriv_tables_c(
            partition, self.q_far
        )

    def _gemm(self, arr: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
        """Apply ``(n_ch, nb, nq) @ mat_b`` via compiled dense GEMM."""
        n_ch, nb, nq = arr.shape
        return _run_gemm_dense(
            arr.reshape(n_ch * nb, nq), mat_b, backend="loopty-c"
        ).reshape(n_ch, nb, mat_b.shape[1])

    def _to_gl(self, partition: BoxPartition, w_real: np.ndarray) -> np.ndarray:
        """Anterpolate ``(n_pts, n_ch)`` real weights and map to leaf GL nodes."""
        q_c = np.stack([
            _run_anterp_modes(
                partition, self.mode_axes, self.q_far, w_real[:, c],
                backend="loopty-c", queue=None, transform="cpu",
                cheb_tables=self.val_tabs,
            )
            for c in range(w_real.shape[1])
        ])
        return self._gemm(q_c, self.m_c2g_t)

    def _to_cheb(self, u_gl: np.ndarray) -> np.ndarray:
        """Map leaf GL potentials ``(n_ch, nb, n_q)`` back to Chebyshev modes."""
        return _apply_cplx_real(u_gl, lambda a: self._gemm(a, self.m_g2c_t))

    def _eval_gl_far(
        self, partition: BoxPartition, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        """Evaluate List-2+ far field on leaf GL nodes ``(n_ch, nb, n_q)``."""
        raise NotImplementedError

    def evaluate_modes(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> np.ndarray:
        """Return far-field leaf Chebyshev modes of shape ``(n_ch, nb, n_q)``."""
        w = weights_sorted[:, None] if weights_sorted.ndim == 1 else weights_sorted
        if self.is_complex_kernel:
            q_gl = _apply_cplx_real(w, lambda r: self._to_gl(partition, r))
            return self._to_cheb(
                self._eval_gl_far(partition, q_gl.astype(np.complex128, copy=False),
                                  np.complex128)
            )
        return _apply_cplx_real(w, lambda r: self._to_cheb(
            self._eval_gl_far(partition, self._to_gl(partition, r), np.float64)
        ))

    def evaluate_values(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate scalar far-field potentials for 1D or 2D ``weights_sorted``."""
        t0, u_c = time.perf_counter(), self.evaluate_modes(partition, weights_sorted)
        w0 = np.zeros(len(partition.pts_sorted))
        pot = _apply_cplx_real(
            u_c,
            lambda ur: np.column_stack([
                _run_interp_modes(
                    partition, self.mode_axes, self.q_far, w0, ur[c], 0.0,
                    backend="loopty-c", queue=None, transform="cpu",
                    cheb_tables=self.val_tabs,
                )
                for c in range(ur.shape[0])
            ]),
        )
        res = pot[:, 0] if weights_sorted.ndim == 1 else pot
        return np.ascontiguousarray(res), (time.perf_counter() - t0) * 1e3

    def evaluate_values_and_grads(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Evaluate values ``(n_pts, n_ch)`` and gradients ``(n_pts, dim, n_ch)``."""
        t0, u_c = time.perf_counter(), self.evaluate_modes(partition, weights_sorted)
        n_ch, n_pts = u_c.shape[0], len(partition.pts_sorted)

        def _vg(ur: np.ndarray) -> np.ndarray:
            buf = np.empty((n_pts, self.dim + 1, n_ch))
            for c in range(n_ch):
                v_c, g_c = _interp_cheb_grad_c(
                    partition, self.mode_axes, ur[c], self.val_tabs, self.deriv_tabs
                )
                buf[:, 0, c], buf[:, 1:, c] = v_c, np.column_stack(g_c)
            return buf

        vg = _apply_cplx_real(u_c, _vg)
        return (
            np.ascontiguousarray(vg[:, 0]), np.ascontiguousarray(vg[:, 1:]),
            (time.perf_counter() - t0) * 1e3,
        )


class SparseSurfaceFarFieldBridge(_SurfaceFarFieldBridgeBase):
    """Occupied-only sparse surface/curve far-field bridge to ``TaylorM2L``."""

    def __init__(
        self, queue: cl.CommandQueue, partition: BoxPartition, *, q_far: int,
        tol: float, kernel_type: KernelKind, param: float = 0.0,
    ) -> None:
        self.queue = queue
        dim, level, q_f = partition.dim, partition.level, int(q_far)
        w, h, n_side = partition.domain_width, partition.h, partition.n_side
        keys = sorted({
            (lv, tuple(int(v) >> (level - lv) for v in row))
            for row in partition.box_ijk for lv in range(level, -1, -1)
        })
        try:
            from boxtree import make_tree_of_boxes_root
            from sumpy.array_context import PyOpenCLArrayContext

            from volumential.fmm import taylor_m2l as _tm2l
            from volumential.mesh import tree as _vtree
        except ImportError as exc:
            raise ImportError(
                "Install volumential[gpu] (or volumential[inducer]) for "
                "OpenCL/boxtree support required by SparseSurfaceFarFieldBridge."
            ) from exc

        z_d = np.zeros(dim)
        tob = _vtree._build_tob_from_keys(
            make_tree_of_boxes_root((z_d, np.full(dim, w))), keys, w, z_d
        )
        bt = types.SimpleNamespace(
            _tree=tob, coord_dtype=np.float64, root_extent=w, root_vertex=z_d
        )
        ref = 0.5 * h * np.stack(
            [g.ravel() for g in np.meshgrid(*([leggauss(q_f)[0]] * dim),
                                            indexing="ij")], -1
        )
        lc = np.asarray(tob.box_centers)[:, np.asarray(tob.leaf_boxes, np.int64)].T
        ptree = _vtree.build_particle_tree_from_box_tree(
            PyOpenCLArrayContext(queue), bt,
            (lc[:, None] + ref[None]).reshape(-1, dim),
        )
        use_c = native_c_available()
        yuk_s = dim == 3 and kernel_type == "yukawa" and abs(param) * h < 0.5
        cfg = _tm2l.TaylorM2LConfig(
            tol=min(tol, 0.1 * tol) if yuk_s else tol, m2l_mode="auto",
            precision="fp64", kernel_type=kernel_type,
            kappa=param if kernel_type == "yukawa" else 0.0,
            helmholtz_k=param if kernel_type == "helmholtz" else 0.0,
            backend="loopty-c" if use_c else "opencl", use_native_c=use_c,
            pde_conforming=False,
        )
        self.engine: Any = _tm2l.TaylorM2LFarFieldEngine(
            queue, ptree, quad_order=q_f, near_field_table=None, config=cfg,
            dtype=np.complex128 if kernel_type == "helmholtz" else np.float64,
        )
        self.tree = self.engine.tree

        def _h(a: Any, dt: Any = np.float64) -> np.ndarray:
            return np.asarray(to_host(queue, a), dtype=dt)

        t_c = _h(self.tree.box_centers)
        t_c = t_c.T if (t_c.ndim == 2 and t_c.shape[0] == dim) else t_c
        self.leaf_boxes = _h(self.engine.traversal.target_boxes, np.int32)
        leaf_c = t_c[self.leaf_boxes]
        st = np.array([n_side ** (dim - 1 - a) for a in range(dim)], np.int64)
        oct_m = {int(f): i for i, f in enumerate(partition.box_ijk.astype(int) @ st)}
        leaf_ijk = np.clip(np.floor(leaf_c / h).astype(np.int64), 0, n_side - 1)
        self.leaf_to_oct = np.array([oct_m[int(f)] for f in leaf_ijk @ st], np.int32)
        self.leaf_src_starts = _h(self.tree.box_source_starts, np.int64)[
            self.leaf_boxes
        ]
        self.n_vol_dofs, n_q = int(self.tree.nsources), q_f**dim
        self.all_dense_contig = bool(
            np.all(self.leaf_src_starts == np.arange(len(self.leaf_boxes)) * n_q)
        )
        s0 = int(self.leaf_src_starts[0])
        src_c = np.column_stack(
            [_h(self.tree.sources[a])[s0 : s0 + n_q] for a in range(dim)]
        )
        super().__init__(
            partition, q_f, kernel_type, 2.0 * (src_c - leaf_c[0][None]) / h
        )

    def _leaf_transfer(
        self, oct_arr: np.ndarray, vol_arr: np.ndarray, *, to_vol: bool
    ) -> None:
        """Scatter/gather leaf GL values between occupied-box and tree layouts."""
        n_ch, _, n_q = oct_arr.shape
        if self.all_dense_contig:
            v3 = vol_arr.reshape(n_ch, len(self.leaf_boxes), n_q)
            if to_vol:
                v3[:] = oct_arr[:, self.leaf_to_oct, :]
            else:
                oct_arr[:, self.leaf_to_oct, :] = v3
            return
        for ti, oi in enumerate(self.leaf_to_oct):
            s0 = int(self.leaf_src_starts[ti])
            if to_vol:
                vol_arr[:, s0 : s0 + n_q] = oct_arr[:, oi, :]
            else:
                oct_arr[:, oi, :] = vol_arr[:, s0 : s0 + n_q]

    def _eval_gl_far(
        self, partition: BoxPartition, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        """Evaluate ``TaylorM2L`` List-2+ far field for ``(n_ch, nb, n_q)``."""
        del partition
        n_ch, nb, n_q = q_gl.shape
        src = np.zeros((n_ch, self.n_vol_dofs), dtype=dtype)
        self._leaf_transfer(q_gl, src, to_vol=True)
        eng = self.engine
        if n_ch > 1 and not (
            eng.m2l_mode == "monomial_exp" and eng.basis_kind == "legendre"
        ):
            pot_b = eng.solve_batch(
                src, src, rhs_axis=0, reorder_sources=False,
                reorder_potentials=False, exclude_list1=True,
            )
        else:
            ad, pots = eng.traversal, []
            ls_tp = ad.level_start_target_or_target_parent_box_nrs
            b_tp = ad.target_or_target_parent_boxes
            for ch in range(n_ch):
                mp = eng.coarsen_multipoles(
                    ad.level_start_source_parent_box_nrs, ad.source_parent_boxes,
                    eng.form_multipoles(
                        ad.level_start_source_box_nrs, ad.source_boxes, (src[ch],)
                    )[0],
                )[0]
                loc = eng.refine_locals(
                    ls_tp, b_tp,
                    eng.multipole_to_local(ls_tp, b_tp, None, None, mp)[0],
                )[0]
                pt = eng.eval_locals(
                    ad.level_start_target_box_nrs, ad.target_boxes, loc
                )[0]
                pots.append(np.asarray(to_host(self.queue, pt[0]), dtype=dtype))
            pot_b = np.stack(pots, axis=0)
        u_gl = np.zeros((n_ch, nb, n_q), dtype=dtype)
        self._leaf_transfer(u_gl, pot_b, to_vol=False)
        return u_gl


class _NativeCPUSurfaceFarFieldBridge(_SurfaceFarFieldBridgeBase):
    """Pure-CPU occupied-box List-2+ surface/curve bridge without OpenCL."""

    def __init__(
        self, partition: BoxPartition, *, q_far: int, kernel_type: KernelKind,
        param: float = 0.0,
    ) -> None:
        self.param = float(param)
        gl = leggauss(int(q_far))[0]
        self.xi_gl = np.ascontiguousarray(np.stack(
            [g.ravel() for g in np.meshgrid(*([gl] * partition.dim), indexing="ij")],
            -1,
        ), np.float64)
        super().__init__(partition, q_far, kernel_type, self.xi_gl)

    def _eval_gl_far(
        self, partition: BoxPartition, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        """Evaluate List-2+ far field via per-box BLAS GEMM on pure CPU."""
        n_ch, nb, nq = q_gl.shape
        x_gl = partition.box_centers[:, None] + (0.5 * partition.h) * self.xi_gl
        ijk, q_t = partition.box_ijk, np.ascontiguousarray(np.moveaxis(q_gl, 0, -1))
        u_t = np.zeros((nb, nq, n_ch), dtype=dtype)
        for bt in range(nb):
            far = np.flatnonzero(np.max(np.abs(ijk - ijk[bt]), axis=1) >= 2)
            if far.size > 0:
                src = x_gl[far].reshape(-1, self.dim)
                dist = np.linalg.norm(x_gl[bt][:, None] - src[None], axis=-1)
                k_m = eval_free_space_kernel(
                    dist, dim=self.dim,
                    kernel_type=self.kernel_type, param=self.param,
                )
                u_t[bt] = k_m @ q_t[far].reshape(-1, n_ch)
        return np.ascontiguousarray(np.moveaxis(u_t, -1, 0))
