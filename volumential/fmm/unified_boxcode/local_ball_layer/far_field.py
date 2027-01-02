# SPDX-License-Identifier: MIT
"""Sparse surface-tree Chebyshev far-field bridge for local-ball layer solvers."""

from __future__ import annotations

import time
import types
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode import (
    _local_ball_kernels as _lbk,
    proxy_list1 as _pl1,
    solver as _sol,
)
from volumential.fmm.unified_boxcode.proxy_list1 import BoxPartition
from volumential.fmm.unified_boxcode.windows import KernelKind


if TYPE_CHECKING:
    import pyopencl as cl

def _build_cheb_val_deriv_tables_c(
    part: BoxPartition, q_ord: int
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    np_, ihh = len(part.pts_sorted), np.float64(2.0 / part.h)
    fn, ts, dts = _lbk.compile_cheb_val_deriv_table_c(q_ord, "float64"), [], []
    f0, f1, f2 = np.float64(0.0), np.float64(1.0), np.float64(2.0)
    for a in range(part.dim):
        tx, dtx = np.empty((np_, q_ord)), np.empty((np_, q_ord))
        ca = np.ascontiguousarray(part.box_centers[:, a], np.float64)
        fn(part.pts_axes[a], ca, part.pt_box, ihh, f1, f2, f0, tx, dtx)
        ts.append(tx)
        dts.append(dtx)
    return tuple(ts), tuple(dts)
def _interp_vg_modes(
    part: BoxPartition, m_ax: tuple[np.ndarray, ...], u_m: np.ndarray,
    vt: tuple[np.ndarray, ...], dt: tuple[np.ndarray, ...],
) -> np.ndarray:
    dim, nc, np_ = part.dim, u_m.shape[0], len(part.pts_sorted)
    fn = _lbk.compile_cheb_grad_interp_c(dim, "float64")
    vs, ds = np.ascontiguousarray(np.stack(vt), float), np.ascontiguousarray(
        np.stack(dt), float
    )
    ma = np.ascontiguousarray(np.stack(m_ax), np.int32)
    buf, vg = np.empty((np_, dim + 1, nc)), np.empty((np_, dim + 1))
    f0 = np.float64(0.0)
    for c in range(nc):
        fn(vs, ds, part.pt_box, ma, np.ascontiguousarray(u_m[c], float), f0, vg)
        buf[:, :, c] = vg
    return buf
class _SurfaceFarFieldBridgeBase(_sol._FarFieldBridgeBase):
    def __init__(
        self, part: BoxPartition, q_far: int, kernel_type: KernelKind,
        xi_gl: np.ndarray,
    ) -> None:
        self._init_cheb_transfer(part, q_far, kernel_type, xi_gl)
        self.val_tabs, self.deriv_tabs = _build_cheb_val_deriv_tables_c(
            part, self.q_far
        )
    def evaluate_modes(
        self, part: BoxPartition, weights_sorted: np.ndarray
    ) -> np.ndarray:
        """Return far-field leaf Chebyshev modes of shape ``(n_ch, nb, n_q)``."""
        return self._eval_modes_with_tabs(part, weights_sorted, self.val_tabs)
    def evaluate_values(
        self, part: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate scalar far-field potentials for 1D or 2D ``weights_sorted``."""
        return self._eval_values_with_tabs(part, weights_sorted, self.val_tabs)
    def evaluate_values_and_grads(
        self, part: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Evaluate values ``(n_pts, n_ch)`` and gradients ``(n_pts, dim, n_ch)``."""
        t0, uc = time.perf_counter(), self.evaluate_modes(part, weights_sorted)
        vg = _pl1._apply_complex_linear(
            uc, lambda ur: _interp_vg_modes(
                part, self.mode_axes, ur, self.val_tabs, self.deriv_tabs
            )
        )
        return (np.ascontiguousarray(vg[:, 0]), np.ascontiguousarray(vg[:, 1:]),
                (time.perf_counter() - t0) * 1e3)
class SparseSurfaceFarFieldBridge(_SurfaceFarFieldBridgeBase):
    """Occupied-only sparse surface/curve far-field bridge to ``TaylorM2L``."""
    def __init__(
        self, queue: cl.CommandQueue, part: BoxPartition, *, q_far: int,
        tol: float, kernel_type: KernelKind, param: float = 0.0,
    ) -> None:
        self._ocl_queue, (dim, lv, qf, w, h) = (
            queue, (part.dim, part.level, int(q_far), part.domain_width, part.h)
        )
        keys = sorted({(kl, tuple(int(v) >> (lv - kl) for v in row))
                       for row in part.box_ijk for kl in range(lv, -1, -1)})
        try:
            from boxtree import make_tree_of_boxes_root
            from sumpy.array_context import PyOpenCLArrayContext

            from volumential.mesh import tree as _vtree
        except ImportError as exc:
            raise ImportError(
                "Install volumential[gpu] (or volumential[inducer]) for "
                "OpenCL/boxtree support required by SparseSurfaceFarFieldBridge."
            ) from exc
        zd = np.zeros(dim)
        tob = _vtree._build_tob_from_keys(
            make_tree_of_boxes_root((zd, np.full(dim, w))), keys, w, zd
        )
        bt = types.SimpleNamespace(
            _tree=tob, coord_dtype=np.float64, root_extent=w, root_vertex=zd
        )
        lc = np.asarray(tob.box_centers)[:, np.asarray(tob.leaf_boxes, np.int64)].T
        ptree = _vtree.build_particle_tree_from_box_tree(
            PyOpenCLArrayContext(queue), bt,
            (lc[:, None] + (0.5 * h * _sol._gl_nodes_nd(dim, qf))[None]).reshape(
                -1, dim
            ),
        )
        yuk_s = dim == 3 and kernel_type == "yukawa" and abs(param) * h < 0.5
        self.engine = _sol._build_taylor_engine(
            queue, ptree, quad_order=qf, tol=min(tol, 0.1 * tol) if yuk_s else tol,
            m2l_mode="auto", precision="fp64", kernel_type=kernel_type,
            kappa=param if kernel_type == "yukawa" else 0.0,
            helmholtz_k=param if kernel_type == "helmholtz" else 0.0,
            backend="loopty-c" if native_c_available() else "opencl",
            pde_conforming=False, caller="SparseSurfaceFarFieldBridge",
        )
        self.tree = self.engine.tree
        self.leaf_boxes, lf, self.leaf_src_starts, xi_gl, self.n_vol_dofs = (
            _sol._taylor_leaf_info(queue, self.engine, part, qf)
        )
        _, self.leaf_to_oct, self.all_dense_contig = _sol._map_box_flat(
            part, lf, self.leaf_src_starts, qf**dim
        )
        super().__init__(part, qf, kernel_type, xi_gl)
    def _eval_gl_far(
        self, part: BoxPartition, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        del part
        return self._eval_taylor_gl_far(
            self._ocl_queue, self.engine, q_gl, dtype,
            np.arange(len(self.leaf_boxes), dtype=np.int32), self.leaf_to_oct,
            self.leaf_src_starts, self.n_vol_dofs, self.all_dense_contig,
            use_batch=True,
        )
class _NativeCPUSurfaceFarFieldBridge(_SurfaceFarFieldBridgeBase):
    def __init__(
        self, part: BoxPartition, *, q_far: int, kernel_type: KernelKind,
        param: float = 0.0,
    ) -> None:
        self.param, self.xi_gl = float(param), _sol._gl_nodes_nd(part.dim, q_far)
        super().__init__(part, q_far, kernel_type, self.xi_gl)
    def _eval_gl_far(
        self, part: BoxPartition, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        return _sol._eval_native_cpu_gl_far(
            part, self.xi_gl, q_gl, kernel_type=self.kernel_type,
            param=self.param, dtype=dtype,
        )
