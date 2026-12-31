# SPDX-License-Identifier: MIT
"""Far-field bridges for UnifiedBoxCode (pure-CPU native and TaylorM2L)."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import CPUBackend
from volumential.fmm.pde_recurrence import (
    eval_yukawa_2d,
    l2p_helmholtz_2d,
    l2p_helmholtz_3d,
    l2p_laplace_2d,
    l2p_laplace_3d,
    l2p_yukawa_3d,
    p2m_helmholtz_2d,
    p2m_helmholtz_3d,
    p2m_laplace_2d,
    p2m_laplace_3d,
    p2m_yukawa_3d,
)
from volumential.fmm.unified_boxcode.kernels import _require_pyopencl
from volumential.fmm.unified_boxcode.proxy_list1 import (
    BoxPartition,
    _run_anterp_modes,
    _run_gemm_dense,
    _run_interp_modes,
    build_cheb_tables_c,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    eval_free_space_kernel,
)


if TYPE_CHECKING:
    import pyopencl as cl

    from volumential.fmm.unified_boxcode.solver._solver import (
        FarFieldP2MMode,
        UnifiedBoxCodeConfig,
    )


def _cheb_to_gl_transfer_matrix(
    xi_gl_leaf: np.ndarray, dim: int, q_far: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact ``(n_q_far, n_q_far)`` transfer matrix matching leaf GL order."""
    n_q = len(xi_gl_leaf)
    grids = np.meshgrid(*([np.arange(q_far)] * dim), indexing="ij")
    full_modes = np.stack([g.ravel() for g in grids], axis=-1).astype(np.int32)
    v_axes = []
    for a in range(dim):
        x = xi_gl_leaf[:, a]
        va = np.empty((n_q, q_far), dtype=np.float64)
        va[:, 0] = 1.0
        if q_far > 1:
            va[:, 1] = x
        for k in range(2, q_far):
            va[:, k] = 2.0 * x * va[:, k - 1] - va[:, k - 2]
        v_axes.append(va)
    v_nd = v_axes[0][:, full_modes[:, 0]].copy()
    for a in range(1, dim):
        v_nd *= v_axes[a][:, full_modes[:, a]]
    return np.ascontiguousarray(np.linalg.inv(v_nd).T, dtype=np.float64), full_modes


class _FarFieldBridgeBase:
    """Shared Chebyshev-to-GL far-field transfer helpers."""

    dim: int
    level: int
    q_far: int
    n_q_far: int
    kernel_type: KernelKind
    kernel_param: float
    backend: CPUBackend
    transform: str
    queue: cl.CommandQueue | None
    m_c2g_t: np.ndarray
    m_g2c_t: np.ndarray
    mode_axes: tuple[np.ndarray, ...]

    def _init_cheb_transfer(self, xi_gl: np.ndarray) -> np.ndarray:
        """Compute Chebyshev-to-GL transfer matrices and return ``full_modes``."""
        m_c2g, full_modes = _cheb_to_gl_transfer_matrix(xi_gl, self.dim, self.q_far)
        self.m_c2g_t = np.ascontiguousarray(m_c2g.T, dtype=np.float64)
        self.m_g2c_t = np.ascontiguousarray(m_c2g, dtype=np.float64)
        self.mode_axes = tuple(
            np.ascontiguousarray(full_modes[:, a], dtype=np.int32)
            for a in range(self.dim)
        )
        return full_modes

    def _anterp_gl(
        self,
        partition: BoxPartition,
        w_ch: np.ndarray,
        tabs: tuple[np.ndarray, ...] | None,
    ) -> np.ndarray:
        """Anterpolate a real point-weight channel to GL proxy box charges."""
        q_c = _run_anterp_modes(
            partition,
            self.mode_axes,
            self.q_far,
            w_ch,
            backend=self.backend,
            queue=self.queue,
            transform=self.transform,
            cheb_tables=tabs,
        )
        return _run_gemm_dense(
            q_c,
            self.m_c2g_t,
            backend=self.backend,
            queue=self.queue,
            transform=self.transform,
        )

    def _interp_gl(
        self,
        partition: BoxPartition,
        w_ref: np.ndarray,
        u_ch: np.ndarray,
        tabs: tuple[np.ndarray, ...] | None,
    ) -> np.ndarray:
        """Interpolate a real GL far-field potential channel back to points."""
        u_c = _run_gemm_dense(
            u_ch,
            self.m_g2c_t,
            backend=self.backend,
            queue=self.queue,
            transform=self.transform,
        )
        return _run_interp_modes(
            partition,
            self.mode_axes,
            self.q_far,
            w_ref,
            u_c,
            0.0,
            backend=self.backend,
            queue=self.queue,
            transform=self.transform,
            cheb_tables=tabs,
        )


class _NativeCPUFarFieldBridge(_FarFieldBridgeBase):
    """Pure-CPU Loopty-C List-2+ far-field bridge without OpenCL or boxtree."""

    def __init__(
        self, partition: BoxPartition, *, q_far: int, config: UnifiedBoxCodeConfig
    ) -> None:
        self.dim = partition.dim
        self.level = partition.level
        self.q_far = int(q_far)
        self.n_q_far = int(self.q_far**self.dim)
        self.kernel_type = config.kernel_type
        self.kernel_param = config.kernel_param
        self.is_complex_kernel = self.kernel_type == "helmholtz"
        self.backend = "loopty-c"
        self.transform = "auto"
        self.queue = None

        gl_x, _ = leggauss(self.q_far)
        grids = np.meshgrid(*([gl_x] * self.dim), indexing="ij")
        self.xi_gl = np.ascontiguousarray(
            np.stack([g.ravel() for g in grids], axis=-1), dtype=np.float64
        )
        self._init_cheb_transfer(self.xi_gl)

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
        tabs = build_cheb_tables_c(partition, self.q_far)

        nb, nq, dim = partition.n_boxes, self.n_q_far, self.dim
        q_gl = np.empty(
            (nb, nq, n_rhs), dtype=np.complex128 if is_cplx_w else np.float64
        )
        for r in range(n_rhs):
            q_re = self._anterp_gl(partition, np.real(w_2d[:, r]), tabs)
            q_gl[:, :, r] = (
                q_re + 1j * self._anterp_gl(partition, np.imag(w_2d[:, r]), tabs)
                if is_cplx_w
                else q_re
            )

        x_gl = (
            partition.box_centers[:, None, :]
            + (0.5 * partition.h) * self.xi_gl[None, :, :]
        )
        ijk = partition.box_ijk
        u_gl = np.zeros(
            (nb, nq, n_rhs), dtype=np.complex128 if is_cplx_out else np.float64
        )
        for bt in range(nb):
            far_src = np.flatnonzero(np.max(np.abs(ijk - ijk[bt]), axis=1) >= 2)
            if far_src.size == 0:
                continue
            dist = np.linalg.norm(
                x_gl[bt][:, None, :] - x_gl[far_src].reshape(-1, dim)[None, :, :],
                axis=-1,
            )
            k_mat = eval_free_space_kernel(
                dist, dim=dim, kernel_type=self.kernel_type, param=self.kernel_param
            )
            u_gl[bt] = k_mat @ q_gl[far_src].reshape(-1, n_rhs)

        n_pts = len(partition.pts_sorted)
        w_zero = np.zeros(n_pts, dtype=np.float64)
        pot_out = np.empty(
            (n_pts, n_rhs), dtype=np.complex128 if is_cplx_out else np.float64
        )
        for r in range(n_rhs):
            p_re = self._interp_gl(partition, w_zero, np.real(u_gl[:, :, r]), tabs)
            pot_out[:, r] = (
                p_re
                + 1j
                * self._interp_gl(partition, w_zero, np.imag(u_gl[:, :, r]), tabs)
                if is_cplx_out
                else p_re
            )
        return np.ascontiguousarray(pot_out[:, 0] if is_1d else pot_out), (
            time.perf_counter() - t0
        ) * 1e3


_P2M_FUNCS = {
    (3, "laplace"): (p2m_laplace_3d, False, True),
    (3, "yukawa"): (p2m_yukawa_3d, True, True),
    (3, "helmholtz"): (p2m_helmholtz_3d, True, True),
    (2, "laplace"): (p2m_laplace_2d, False, False),
    (2, "helmholtz"): (p2m_helmholtz_2d, True, False),
}
_L2P_FUNCS = {
    (3, "laplace"): (l2p_laplace_3d, False, True),
    (3, "yukawa"): (l2p_yukawa_3d, True, True),
    (3, "helmholtz"): (l2p_helmholtz_3d, True, True),
    (2, "laplace"): (l2p_laplace_2d, False, False),
    (2, "helmholtz"): (l2p_helmholtz_2d, True, False),
}


class _TaylorFarFieldBridge(_FarFieldBridgeBase):
    """Far-field bridge connecting :class:`BoxPartition` to ``TaylorM2L``."""

    def __init__(
        self,
        queue: cl.CommandQueue,
        partition: BoxPartition,
        *,
        q_far: int,
        config: UnifiedBoxCodeConfig,
    ) -> None:
        self.queue = queue
        self.dim = partition.dim
        self.level = partition.level
        self.far_field_p2m_mode: FarFieldP2MMode = config.far_field_p2m_mode
        self.kernel_type: KernelKind = config.kernel_type
        self.kernel_param: float = config.kernel_param
        self.q_far = 2 if self.far_field_p2m_mode == "recurrence" else int(q_far)
        self.n_q_far = int(self.q_far**self.dim)
        self.backend: CPUBackend = config.effective_backend
        self.transform = config.transform

        width, h, n_side = partition.domain_width, partition.h, partition.n_side
        try:
            from volumential.fmm.taylor_m2l import (
                TaylorM2LConfig,
                TaylorM2LFarFieldEngine,
                build_1d_dyadic_plan,
            )
        except ImportError as exc:
            raise ImportError(
                "Install volumential[gpu] for OpenCL support "
                "(required by TaylorM2LFarFieldEngine far-field bridge)."
            ) from exc

        if self.dim == 1:
            tree_or_plan: Any = build_1d_dyadic_plan(
                queue, quad_order=self.q_far, level=self.level, a=0.0, b=width
            )[0]
        else:
            try:
                from sumpy.array_context import PyOpenCLArrayContext

                from volumential.mesh.meshgen import MeshGen2D, MeshGen3D
                from volumential.mesh.tree import build_particle_tree_from_box_tree
            except ImportError as exc:
                raise ImportError(
                    "Install volumential[gpu,bie] (or volumential[inducer]) "
                    "for OpenCL/boxtree support required by _TaylorFarFieldBridge."
                ) from exc
            mesh_cls = MeshGen2D if self.dim == 2 else MeshGen3D
            mesh = mesh_cls(
                self.q_far,
                self.level + 1,
                a=cast(Any, 0.0),
                b=cast(Any, width),
                queue=queue,
            )
            tree_or_plan = build_particle_tree_from_box_tree(
                PyOpenCLArrayContext(queue), mesh.boxtree, mesh.get_q_points()
            )

        t_cfg = TaylorM2LConfig(
            tol=config.tol,
            m2l_mode=config.m2l_mode,
            precision=config.precision,
            kernel_type=config.kernel_type,
            kappa=config.kappa,
            helmholtz_k=config.helmholtz_k,
            backend=self.backend,
            use_native_c=(self.backend == "loopty-c"),
            pde_conforming=False,
            basis="recurrence"
            if self.far_field_p2m_mode == "recurrence"
            else "auto",
        )
        self.engine: Any = TaylorM2LFarFieldEngine(
            queue,
            tree_or_plan,
            quad_order=self.q_far,
            near_field_table=None,
            config=t_cfg,
            dtype=np.complex128 if config.kernel_type == "helmholtz" else np.float64,
        )
        self.tree = self.engine.tree

        t_centers = np.asarray(
            to_host(queue, self.tree.box_centers), dtype=np.float64
        )
        if t_centers.ndim == 2 and t_centers.shape[0] == self.dim:
            t_centers = t_centers.T
        elif t_centers.ndim == 1:
            t_centers = t_centers[:, None]
        self.leaf_boxes = np.asarray(
            to_host(queue, self.engine.traversal.target_boxes), dtype=np.int32
        )
        leaf_centers = t_centers[self.leaf_boxes]
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)], dtype=np.int64
        )
        self.leaf_flat = (
            np.clip(np.floor(leaf_centers / h).astype(np.int64), 0, n_side - 1)
            @ strides
        )
        self.leaf_src_starts = np.asarray(
            to_host(queue, self.tree.box_source_starts), dtype=np.int64
        )[self.leaf_boxes]
        self.n_vol_dofs = int(self.tree.nsources)
        lev_start = int(self.engine._level_start_box_nrs[self.level])
        self.leaf_local_ids = np.ascontiguousarray(
            self.leaf_boxes - lev_start, dtype=np.int32
        )
        self._rec_diag_scale = (
            self._build_recurrence_diag_scale(h)
            if self.far_field_p2m_mode == "recurrence"
            else None
        )

        s0 = int(self.leaf_src_starts[0])
        src_coords = np.column_stack(
            [
                np.asarray(to_host(queue, self.tree.sources[a]), dtype=np.float64)[
                    s0 : s0 + self.n_q_far
                ]
                for a in range(self.dim)
            ]
        )
        self.full_modes = self._init_cheb_transfer(
            2.0 * (src_coords - leaf_centers[0][None, :]) / h
        )

    def _build_recurrence_diag_scale(self, h: float) -> np.ndarray:
        """Compute diagonal scaling mapping scattered modes to leaf basis."""
        from volumential.fmm.taylor_m2l import R_CUBE_CIRCUM, SO3BasisSpec

        bas = self.engine.basis_for_level(self.level)
        if not isinstance(bas, SO3BasisSpec):
            return np.ones(bas.n_modes, dtype=np.float64)
        scale = np.empty(bas.n_modes, dtype=np.float64)
        alpha = abs(float(self.kernel_param)) * R_CUBE_CIRCUM * float(h)
        is_bessel = (
            self.kernel_type in ("yukawa", "helmholtz") and bas.param_b > 1e-14
        )
        ratio = 1.0
        for ell in range(bas.order + 1):
            if is_bessel and ell > 0:
                ratio *= alpha / float(2 * ell + 1)
            rad = float(bas.radial_c0[ell]) * (ratio if is_bessel else 1.0)
            norm_l = math.sqrt((2.0 * ell + 1.0) / (4.0 * math.pi))
            base = ell * ell
            scale[base] = rad * norm_l
            for m in range(1, ell + 1):
                sc = rad * (norm_l if (m & 1) == 0 else -norm_l)
                scale[base + 2 * m - 1] = scale[base + 2 * m] = sc
        return np.ascontiguousarray(scale, dtype=np.float64)

    def _map_partition_boxes(
        self, partition: BoxPartition
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Map *partition* leaf boxes onto TaylorM2L leaf ordering."""
        n_side = partition.n_side
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)], dtype=np.int64
        )
        oct_lookup = {
            int(f): i
            for i, f in enumerate(partition.box_ijk.astype(np.int64) @ strides)
        }
        t_to_oct = np.array(
            [oct_lookup.get(int(f), -1) for f in self.leaf_flat], dtype=np.int32
        )
        valid = t_to_oct >= 0
        valid_t, valid_oct = np.where(valid)[0], t_to_oct[valid]
        all_dense = bool(
            len(valid_t) == len(t_to_oct)
            and np.all(
                self.leaf_src_starts == np.arange(len(t_to_oct)) * self.n_q_far
            )
        )
        return valid_t, valid_oct, all_dense

    def _run_scattered_op(
        self, partition: BoxPartition, data: np.ndarray, *, is_p2m: bool
    ) -> np.ndarray:
        """Dispatch Wave-14d scattered ``P2M`` or ``L2P`` on *partition*."""
        p = self.engine.order_for_level(self.level)
        starts = partition.box_offsets[:-1].astype(np.int64, copy=False)
        ends = partition.box_offsets[1:].astype(np.int64, copy=False)
        pts = np.ascontiguousarray(partition.pts_sorted, dtype=np.float64)
        ctrs = np.ascontiguousarray(partition.box_centers, dtype=np.float64)
        r_phys = 0.5 * math.sqrt(float(self.dim)) * partition.h
        radii = np.full(partition.n_boxes, r_phys, dtype=np.float64)
        assert self._rec_diag_scale is not None
        arr = np.ascontiguousarray(
            data if is_p2m else data * self._rec_diag_scale[None, :],
            dtype=np.float64,
        )
        bk: Literal["auto", "loopty-c", "numpy"] = (
            "loopty-c" if self.backend == "loopty-c" else "numpy"
        )
        entry = (_P2M_FUNCS if is_p2m else _L2P_FUNCS).get(
            (self.dim, self.kernel_type)
        )
        if entry is not None:
            fn, has_param, has_norm = entry
            args: list[Any] = [starts, ends, ctrs, radii, pts, arr, p]
            if has_param:
                args.append(self.kernel_param)
            kw: dict[str, Any] = {"backend": bk}
            if has_norm:
                kw["normalization"] = "schmidt"
            out = np.ascontiguousarray(fn(*args, **kw), dtype=np.float64)
        else:
            out = np.zeros(
                (partition.n_boxes, 2 * p + 1) if is_p2m else (len(pts),),
                dtype=np.float64,
            )
            for b in range(partition.n_boxes):
                s0, e0 = int(starts[b]), int(ends[b])
                if e0 <= s0:
                    continue
                phi = eval_yukawa_2d(
                    pts[s0:e0] - ctrs[b], p, self.kernel_param, radius=r_phys
                )
                assert isinstance(phi, np.ndarray)
                if is_p2m:
                    out[b] = arr[s0:e0] @ phi
                else:
                    out[s0:e0] = phi @ arr[b]
        if is_p2m:
            return np.ascontiguousarray(
                out * self._rec_diag_scale[None, :], dtype=np.float64
            )
        return out

    def _translate_m2m_m2l_l2l(self, mpoles: Any) -> Any:
        """Run shared ``M2M -> M2L -> L2L`` upward/downward tree passes."""
        eng, ad = self.engine, self.engine.traversal
        mpoles, _ = eng.coarsen_multipoles(
            ad.level_start_source_parent_box_nrs, ad.source_parent_boxes, mpoles
        )
        loc, _ = eng.multipole_to_local(
            ad.level_start_target_or_target_parent_box_nrs,
            ad.target_or_target_parent_boxes,
            None,
            None,
            mpoles,
        )
        loc, _ = eng.refine_locals(
            ad.level_start_target_or_target_parent_box_nrs,
            ad.target_or_target_parent_boxes,
            loc,
        )
        return loc

    def _eval_far_recurrence_channel(
        self,
        mp_oct_re: np.ndarray,
        mp_oct_im: np.ndarray | None,
        n_boxes: int,
        valid_t: np.ndarray,
        valid_oct: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Translate leaf multipoles directly via M2M -> M2L -> L2L."""
        eng = self.engine
        dt_w = eng.work_dtype
        mpoles = eng.multipole_expansion_zeros()
        leaf_ids = self.leaf_local_ids[valid_t]
        n_modes = eng.n_modes_for_level(self.level)
        n_lev_boxes = int(
            eng._level_start_box_nrs[self.level + 1]
            - eng._level_start_box_nrs[self.level]
        )

        def _upload(dst: Any, src: np.ndarray | None) -> None:
            buf = np.zeros((n_lev_boxes, n_modes), dtype=dt_w)
            if src is not None:
                buf[leaf_ids] = src[valid_oct].astype(dt_w, copy=False)
            if eng._use_native_c:
                dst[:] = buf
            else:
                dst.set(buf, queue=self.queue)

        if eng.is_complex:
            _upload(mpoles[self.level].re, mp_oct_re)
            _upload(mpoles[self.level].im, mp_oct_im)
        else:
            _upload(mpoles[self.level], mp_oct_re)

        loc = self._translate_m2m_m2l_l2l(mpoles)
        loc_oct_re = np.zeros((n_boxes, n_modes), dtype=np.float64)
        if eng.is_complex:
            loc_oct_im = np.zeros((n_boxes, n_modes), dtype=np.float64)
            loc_oct_re[valid_oct] = np.asarray(
                to_host(self.queue, loc[self.level].re)
            )[leaf_ids]
            loc_oct_im[valid_oct] = np.asarray(
                to_host(self.queue, loc[self.level].im)
            )[leaf_ids]
            return loc_oct_re, loc_oct_im
        loc_oct_re[valid_oct] = np.asarray(to_host(self.queue, loc[self.level]))[
            leaf_ids
        ]
        return loc_oct_re, None

    def _evaluate_recurrence(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate List-2/3/4 far field via Wave-14d scattered ``P2M``/``L2P``."""
        t0 = time.perf_counter()
        is_cplx_k, is_cplx_w = (
            self.engine.is_complex,
            bool(np.iscomplexobj(weights_sorted)),
        )
        mp_re = self._run_scattered_op(
            partition, np.real(weights_sorted), is_p2m=True
        )
        mp_im = (
            self._run_scattered_op(partition, np.imag(weights_sorted), is_p2m=True)
            if is_cplx_w
            else None
        )
        valid_t, valid_oct, _ = self._map_partition_boxes(partition)
        if is_cplx_k:
            loc_re, loc_im = self._eval_far_recurrence_channel(
                mp_re, mp_im, partition.n_boxes, valid_t, valid_oct
            )
            assert loc_im is not None
            pot_far: np.ndarray = self._run_scattered_op(
                partition, loc_re, is_p2m=False
            ) + 1j * self._run_scattered_op(partition, loc_im, is_p2m=False)
        else:
            loc_re, _ = self._eval_far_recurrence_channel(
                mp_re, None, partition.n_boxes, valid_t, valid_oct
            )
            pot_re = self._run_scattered_op(partition, loc_re, is_p2m=False)
            if mp_im is not None:
                loc_im_only, _ = self._eval_far_recurrence_channel(
                    mp_im, None, partition.n_boxes, valid_t, valid_oct
                )
                pot_far = pot_re + 1j * self._run_scattered_op(
                    partition, loc_im_only, is_p2m=False
                )
            else:
                pot_far = pot_re
        return pot_far, (time.perf_counter() - t0) * 1e3

    def _eval_far_gl_channel(
        self,
        q_gl_chan: np.ndarray,
        n_boxes: int,
        valid_t: np.ndarray,
        valid_oct: np.ndarray,
        all_dense_contig: bool,
        dtype: Any,
    ) -> np.ndarray:
        """Run one ``TaylorM2L`` far-field pass for a single compatible channel."""
        n_q, n_t = self.n_q_far, len(self.leaf_flat)
        src_flat = np.zeros(self.n_vol_dofs, dtype=dtype)
        if all_dense_contig:
            src_flat.reshape(n_t, n_q)[:] = q_gl_chan[valid_oct]
        else:
            for ti, oi in zip(valid_t, valid_oct, strict=False):
                s0 = int(self.leaf_src_starts[ti])
                src_flat[s0 : s0 + n_q] = q_gl_chan[oi]
        src_arg: Any = (
            src_flat
            if self.backend == "loopty-c"
            else _require_pyopencl()[1].to_device(self.queue, src_flat)
        )
        ad = self.engine.traversal
        mp, _ = self.engine.form_multipoles(
            ad.level_start_source_box_nrs, ad.source_boxes, (src_arg,)
        )
        loc = self._translate_m2m_m2l_l2l(mp)
        pot_tuple, _ = self.engine.eval_locals(
            ad.level_start_target_box_nrs, ad.target_boxes, loc
        )
        pot_flat = np.asarray(to_host(self.queue, pot_tuple[0]), dtype=dtype)
        u_gl = np.zeros((n_boxes, n_q), dtype=dtype)
        if all_dense_contig:
            u_gl[valid_oct] = pot_flat.reshape(n_t, n_q)
        else:
            for ti, oi in zip(valid_t, valid_oct, strict=False):
                s0 = int(self.leaf_src_starts[ti])
                u_gl[oi] = pot_flat[s0 : s0 + n_q]
        return u_gl

    def evaluate(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate exact List-2/3/4 far field on *partition* via ``TaylorM2L``."""
        if weights_sorted.ndim == 2:
            t0 = time.perf_counter()
            cols = [
                self.evaluate(partition, np.ascontiguousarray(weights_sorted[:, r]))[
                    0
                ]
                for r in range(weights_sorted.shape[1])
            ]
            return np.ascontiguousarray(np.column_stack(cols)), (
                time.perf_counter() - t0
            ) * 1e3
        if self.far_field_p2m_mode == "recurrence":
            return self._evaluate_recurrence(partition, weights_sorted)

        t0 = time.perf_counter()
        is_cplx_k, is_cplx_w = (
            self.engine.is_complex,
            bool(np.iscomplexobj(weights_sorted)),
        )
        w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
        far_tabs = (
            build_cheb_tables_c(partition, self.q_far)
            if self.backend == "loopty-c"
            else None
        )

        q_gl_re = self._anterp_gl(partition, w_re, far_tabs)
        q_gl_im = (
            self._anterp_gl(
                partition,
                np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64),
                far_tabs,
            )
            if is_cplx_w
            else None
        )
        valid_t, valid_oct, all_dense = self._map_partition_boxes(partition)

        if is_cplx_k:
            q_gl_c = (
                (q_gl_re + 1j * q_gl_im)
                if q_gl_im is not None
                else q_gl_re.astype(np.complex128, copy=False)
            )
            u_gl = self._eval_far_gl_channel(
                q_gl_c,
                partition.n_boxes,
                valid_t,
                valid_oct,
                all_dense,
                np.complex128,
            )
        else:
            u_gl_re = self._eval_far_gl_channel(
                q_gl_re, partition.n_boxes, valid_t, valid_oct, all_dense, np.float64
            )
            u_gl = (
                u_gl_re
                + 1j
                * self._eval_far_gl_channel(
                    q_gl_im,
                    partition.n_boxes,
                    valid_t,
                    valid_oct,
                    all_dense,
                    np.float64,
                )
                if q_gl_im is not None
                else u_gl_re
            )

        pot_re = self._interp_gl(partition, w_re, np.real(u_gl), far_tabs)
        pot_far: np.ndarray = (
            pot_re + 1j * self._interp_gl(partition, w_re, np.imag(u_gl), far_tabs)
            if (is_cplx_k or is_cplx_w)
            else pot_re
        )
        return pot_far, (time.perf_counter() - t0) * 1e3
