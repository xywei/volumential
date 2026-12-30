# SPDX-License-Identifier: MIT
"""Far-field bridge coupling UnifiedBoxCode to TaylorM2LFarFieldEngine."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from loopty import Rows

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
from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_tab_c,
    compile_dense_gemm_c,
    compile_interpolate_tab_c,
    launch_opencl_1d,
    launch_opencl_2d,
    to_cl,
    unified_anterpolate_schedule,
    unified_dense_gemm_schedule,
    unified_interpolate_schedule,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    BoxPartition,
    build_cheb_tables_c,
)
from volumential.fmm.unified_boxcode.solver._config import (
    FarFieldP2MMode,
    UnifiedBoxCodeConfig,
    _cheb_to_gl_transfer_matrix,
    _require_pyopencl,
)
from volumential.fmm.unified_boxcode.windows import KernelKind


if TYPE_CHECKING:
    import pyopencl as cl


class _TaylorFarFieldBridge:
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

        width = partition.domain_width
        h = partition.h
        n_side = partition.n_side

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
            plan_1d, _, _ = build_1d_dyadic_plan(
                queue,
                quad_order=self.q_far,
                level=self.level,
                a=0.0,
                b=width,
            )
            tree_or_plan: Any = plan_1d
        elif self.dim == 2:
            try:
                from sumpy.array_context import PyOpenCLArrayContext

                from volumential.mesh.meshgen import MeshGen2D
                from volumential.mesh.tree import build_particle_tree_from_box_tree
            except ImportError as exc:
                raise ImportError(
                    "Install volumential[gpu,bie] (or volumential[inducer]) "
                    "for OpenCL/boxtree support required by _TaylorFarFieldBridge."
                ) from exc
            actx = PyOpenCLArrayContext(queue)
            mesh2 = MeshGen2D(
                self.q_far,
                self.level + 1,
                a=cast(Any, 0.0),
                b=cast(Any, width),
                queue=queue,
            )
            tree_or_plan = build_particle_tree_from_box_tree(
                actx, mesh2.boxtree, mesh2.get_q_points()
            )
        else:
            try:
                from sumpy.array_context import PyOpenCLArrayContext

                from volumential.mesh.meshgen import MeshGen3D
                from volumential.mesh.tree import build_particle_tree_from_box_tree
            except ImportError as exc:
                raise ImportError(
                    "Install volumential[gpu,bie] (or volumential[inducer]) "
                    "for OpenCL/boxtree support required by _TaylorFarFieldBridge."
                ) from exc
            actx = PyOpenCLArrayContext(queue)
            mesh3 = MeshGen3D(
                self.q_far,
                self.level + 1,
                a=cast(Any, 0.0),
                b=cast(Any, width),
                queue=queue,
            )
            tree_or_plan = build_particle_tree_from_box_tree(
                actx, mesh3.boxtree, mesh3.get_q_points()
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
            basis=(
                "recurrence" if self.far_field_p2m_mode == "recurrence" else "auto"
            ),
        )
        self.engine = TaylorM2LFarFieldEngine(
            queue,
            tree_or_plan,
            quad_order=self.q_far,
            near_field_table=None,
            config=t_cfg,
            dtype=np.complex128 if config.kernel_type == "helmholtz" else np.float64,
        )
        self.tree = self.engine.tree

        # Match TaylorM2L leaf boxes (in shifted [0, width]^d) to partition.box_ijk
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
        leaf_ijk = np.clip(
            np.floor(leaf_centers / h).astype(np.int64), 0, n_side - 1
        )
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)], dtype=np.int64
        )
        self.leaf_flat = leaf_ijk @ strides

        box_src_starts = np.asarray(
            to_host(queue, self.tree.box_source_starts), dtype=np.int64
        )
        self.leaf_src_starts = box_src_starts[self.leaf_boxes]
        self.n_vol_dofs = int(self.tree.nsources)
        lev_start = int(self.engine._level_start_box_nrs[self.level])
        self.leaf_local_ids = np.ascontiguousarray(
            self.leaf_boxes - lev_start, dtype=np.int32
        )
        self._rec_diag_scale: np.ndarray | None = None
        if self.far_field_p2m_mode == "recurrence":
            self._rec_diag_scale = self._build_recurrence_diag_scale(h)

        # Extract exact local GL coordinates of leaf 0 directly from tree.sources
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
        xi_gl_leaf = 2.0 * (src_coords - c0[None, :]) / h
        m_c2g, full_modes = _cheb_to_gl_transfer_matrix(
            xi_gl_leaf, self.dim, self.q_far
        )
        self.m_c2g_t = np.ascontiguousarray(m_c2g.T, dtype=np.float64)
        self.m_g2c_t = np.ascontiguousarray(m_c2g, dtype=np.float64)
        self.full_modes = full_modes
        self.mode_axes = tuple(
            np.ascontiguousarray(full_modes[:, a], dtype=np.int32)
            for a in range(self.dim)
        )

    def _build_recurrence_diag_scale(self, h: float) -> np.ndarray:
        """Compute diagonal scaling mapping Wave-14d scattered recurrence
        modes directly into the leaf basis of :attr:`engine`.
        """
        from volumential.fmm.taylor_m2l import R_CUBE_CIRCUM, SO3BasisSpec

        bas = self.engine.basis_for_level(self.level)
        if not isinstance(bas, SO3BasisSpec):
            return np.ones(bas.n_modes, dtype=np.float64)
        p = bas.order
        n_modes = bas.n_modes
        scale = np.empty(n_modes, dtype=np.float64)
        r_phys = R_CUBE_CIRCUM * float(h)
        alpha = abs(float(self.kernel_param)) * r_phys
        is_bessel = (
            self.kernel_type in ("yukawa", "helmholtz") and bas.param_b > 1e-14
        )
        # ratio_l = (alpha)^l / (2l + 1)!! computed stably without overflow
        ratio = 1.0
        for ell in range(p + 1):
            if is_bessel and ell > 0:
                ratio *= alpha / float(2 * ell + 1)
            rad_factor = float(bas.radial_c0[ell]) * (ratio if is_bessel else 1.0)
            norm_l = math.sqrt((2.0 * ell + 1.0) / (4.0 * math.pi))
            base = ell * ell
            scale[base] = rad_factor * norm_l
            for m in range(1, ell + 1):
                sc = rad_factor * (norm_l if (m & 1) == 0 else -norm_l)
                scale[base + 2 * m - 1] = sc
                scale[base + 2 * m] = sc
        return np.ascontiguousarray(scale, dtype=np.float64)

    def _run_scattered_p2m_real(
        self, partition: BoxPartition, w_real: np.ndarray
    ) -> np.ndarray:
        """Run Wave-14d :math:`O(p^2)` scattered ``P2M`` on *partition*."""
        p = self.engine.order_for_level(self.level)
        starts = partition.box_offsets[:-1].astype(np.int64, copy=False)
        ends = partition.box_offsets[1:].astype(np.int64, copy=False)
        pts = np.ascontiguousarray(partition.pts_sorted, dtype=np.float64)
        ctrs = np.ascontiguousarray(partition.box_centers, dtype=np.float64)
        r_phys = 0.5 * math.sqrt(float(self.dim)) * partition.h
        radii = np.full(partition.n_boxes, r_phys, dtype=np.float64)
        w64 = np.ascontiguousarray(w_real, dtype=np.float64)
        bk: Literal["auto", "loopty-c", "numpy"] = (
            "loopty-c" if self.backend == "loopty-c" else "numpy"
        )
        if self.dim == 3:
            if self.kernel_type == "laplace":
                mp = p2m_laplace_3d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    w64,
                    p,
                    normalization="schmidt",
                    backend=bk,
                )
            elif self.kernel_type == "yukawa":
                mp = p2m_yukawa_3d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    w64,
                    p,
                    self.kernel_param,
                    normalization="schmidt",
                    backend=bk,
                )
            else:
                mp = p2m_helmholtz_3d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    w64,
                    p,
                    self.kernel_param,
                    normalization="schmidt",
                    backend=bk,
                )
        elif self.kernel_type == "laplace":
            mp = p2m_laplace_2d(starts, ends, ctrs, radii, pts, w64, p, backend=bk)
        elif self.kernel_type == "helmholtz":
            mp = p2m_helmholtz_2d(
                starts,
                ends,
                ctrs,
                radii,
                pts,
                w64,
                p,
                self.kernel_param,
                backend=bk,
            )
        else:
            n_modes = 2 * p + 1
            mp = np.zeros((partition.n_boxes, n_modes), dtype=np.float64)
            for b in range(partition.n_boxes):
                s0, e0 = int(starts[b]), int(ends[b])
                if e0 <= s0:
                    continue
                phi = eval_yukawa_2d(
                    pts[s0:e0] - ctrs[b],
                    p,
                    self.kernel_param,
                    radius=r_phys,
                )
                assert isinstance(phi, np.ndarray)
                mp[b] = w64[s0:e0] @ phi
        assert self._rec_diag_scale is not None
        return np.ascontiguousarray(
            mp.astype(np.float64, copy=False) * self._rec_diag_scale[None, :],
            dtype=np.float64,
        )

    def _run_scattered_l2p_real(
        self, partition: BoxPartition, loc_real: np.ndarray
    ) -> np.ndarray:
        """Run Wave-14d :math:`O(p^2)` scattered ``L2P`` on *partition*."""
        p = self.engine.order_for_level(self.level)
        starts = partition.box_offsets[:-1].astype(np.int64, copy=False)
        ends = partition.box_offsets[1:].astype(np.int64, copy=False)
        pts = np.ascontiguousarray(partition.pts_sorted, dtype=np.float64)
        ctrs = np.ascontiguousarray(partition.box_centers, dtype=np.float64)
        r_phys = 0.5 * math.sqrt(float(self.dim)) * partition.h
        radii = np.full(partition.n_boxes, r_phys, dtype=np.float64)
        assert self._rec_diag_scale is not None
        loc_sc = np.ascontiguousarray(
            loc_real.astype(np.float64, copy=False) * self._rec_diag_scale[None, :],
            dtype=np.float64,
        )
        bk: Literal["auto", "loopty-c", "numpy"] = (
            "loopty-c" if self.backend == "loopty-c" else "numpy"
        )
        if self.dim == 3:
            if self.kernel_type == "laplace":
                return np.ascontiguousarray(
                    l2p_laplace_3d(
                        starts,
                        ends,
                        ctrs,
                        radii,
                        pts,
                        loc_sc,
                        p,
                        normalization="schmidt",
                        backend=bk,
                    ),
                    dtype=np.float64,
                )
            if self.kernel_type == "yukawa":
                return np.ascontiguousarray(
                    l2p_yukawa_3d(
                        starts,
                        ends,
                        ctrs,
                        radii,
                        pts,
                        loc_sc,
                        p,
                        self.kernel_param,
                        normalization="schmidt",
                        backend=bk,
                    ),
                    dtype=np.float64,
                )
            return np.ascontiguousarray(
                l2p_helmholtz_3d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    loc_sc,
                    p,
                    self.kernel_param,
                    normalization="schmidt",
                    backend=bk,
                ),
                dtype=np.float64,
            )
        if self.kernel_type == "laplace":
            return np.ascontiguousarray(
                l2p_laplace_2d(
                    starts, ends, ctrs, radii, pts, loc_sc, p, backend=bk
                ),
                dtype=np.float64,
            )
        if self.kernel_type == "helmholtz":
            return np.ascontiguousarray(
                l2p_helmholtz_2d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    loc_sc,
                    p,
                    self.kernel_param,
                    backend=bk,
                ),
                dtype=np.float64,
            )
        pot = np.zeros(len(pts), dtype=np.float64)
        for b in range(partition.n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_yukawa_2d(
                pts[s0:e0] - ctrs[b], p, self.kernel_param, radius=r_phys
            )
            assert isinstance(phi, np.ndarray)
            pot[s0:e0] = phi @ loc_sc[b]
        return pot

    def _eval_far_recurrence_channel(
        self,
        mp_oct_re: np.ndarray,
        mp_oct_im: np.ndarray | None,
        n_boxes: int,
        valid_t: np.ndarray,
        valid_oct: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Translate leaf multipoles directly via M2M -> M2L -> L2L
        (without proxy grid).
        """
        eng = self.engine
        ad = eng.traversal
        dt_w = eng.work_dtype
        mpoles = eng.multipole_expansion_zeros()
        leaf_ids = self.leaf_local_ids[valid_t]
        n_modes = eng.n_modes_for_level(self.level)
        n_lev_boxes = int(
            eng._level_start_box_nrs[self.level + 1]
            - eng._level_start_box_nrs[self.level]
        )

        if eng.is_complex:
            re_buf = np.zeros((n_lev_boxes, n_modes), dtype=dt_w)
            im_buf = np.zeros((n_lev_boxes, n_modes), dtype=dt_w)
            re_buf[leaf_ids] = mp_oct_re[valid_oct].astype(dt_w, copy=False)
            if mp_oct_im is not None:
                im_buf[leaf_ids] = mp_oct_im[valid_oct].astype(dt_w, copy=False)
            if eng._use_native_c:
                mpoles[self.level].re[:] = re_buf
                mpoles[self.level].im[:] = im_buf
            else:
                mpoles[self.level].re.set(re_buf, queue=self.queue)
                mpoles[self.level].im.set(im_buf, queue=self.queue)
        else:
            re_buf = np.zeros((n_lev_boxes, n_modes), dtype=dt_w)
            re_buf[leaf_ids] = mp_oct_re[valid_oct].astype(dt_w, copy=False)
            if eng._use_native_c:
                mpoles[self.level][:] = re_buf
            else:
                mpoles[self.level].set(re_buf, queue=self.queue)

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

        loc_oct_re = np.zeros((n_boxes, n_modes), dtype=np.float64)
        if eng.is_complex:
            loc_re_h = np.asarray(to_host(self.queue, loc[self.level].re))
            loc_im_h = np.asarray(to_host(self.queue, loc[self.level].im))
            loc_oct_im = np.zeros((n_boxes, n_modes), dtype=np.float64)
            loc_oct_re[valid_oct] = loc_re_h[leaf_ids]
            loc_oct_im[valid_oct] = loc_im_h[leaf_ids]
            return loc_oct_re, loc_oct_im
        loc_h = np.asarray(to_host(self.queue, loc[self.level]))
        loc_oct_re[valid_oct] = loc_h[leaf_ids]
        return loc_oct_re, None

    def _evaluate_recurrence(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate List-2/3/4 far field via Wave-14d scattered ``P2M``/``L2P``."""
        t0 = time.perf_counter()
        is_cplx_k = self.engine.is_complex
        is_cplx_w = bool(np.iscomplexobj(weights_sorted))

        w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
        mp_re = self._run_scattered_p2m_real(partition, w_re)
        mp_im = (
            self._run_scattered_p2m_real(
                partition,
                np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64),
            )
            if is_cplx_w
            else None
        )

        n_side = partition.n_side
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)],
            dtype=np.int64,
        )
        oct_flat = partition.box_ijk.astype(np.int64) @ strides
        oct_lookup = {int(f): i for i, f in enumerate(oct_flat)}
        t_to_oct = np.array(
            [oct_lookup.get(int(f), -1) for f in self.leaf_flat], dtype=np.int32
        )
        valid = t_to_oct >= 0
        valid_t = np.where(valid)[0]
        valid_oct = t_to_oct[valid]

        if is_cplx_k:
            loc_re, loc_im = self._eval_far_recurrence_channel(
                mp_re, mp_im, partition.n_boxes, valid_t, valid_oct
            )
            assert loc_im is not None
            pot_re = self._run_scattered_l2p_real(partition, loc_re)
            pot_im = self._run_scattered_l2p_real(partition, loc_im)
            pot_far: np.ndarray = pot_re + 1j * pot_im
        else:
            loc_re, _ = self._eval_far_recurrence_channel(
                mp_re, None, partition.n_boxes, valid_t, valid_oct
            )
            pot_re = self._run_scattered_l2p_real(partition, loc_re)
            if mp_im is not None:
                loc_im_only, _ = self._eval_far_recurrence_channel(
                    mp_im, None, partition.n_boxes, valid_t, valid_oct
                )
                pot_im_only = self._run_scattered_l2p_real(partition, loc_im_only)
                pot_far = pot_re + 1j * pot_im_only
            else:
                pot_far = pot_re

        return pot_far, (time.perf_counter() - t0) * 1e3

    def _run_anterp_far(
        self,
        partition: BoxPartition,
        w_real: np.ndarray,
        cheb_tables: tuple[np.ndarray, ...] | None = None,
    ) -> np.ndarray:
        """Anterpolate real point weights to full ``q_far^d`` Chebyshev modes."""
        dim = self.dim
        nb = partition.n_boxes
        nq = self.n_q_far
        inv_hh = 2.0 / partition.h
        q_c = np.empty((nb, nq), dtype=np.float64)
        if self.backend == "loopty-c":
            tabs = (
                build_cheb_tables_c(partition, self.q_far)
                if cheb_tables is None
                else cheb_tables
            )
            fn = compile_anterpolate_tab_c(dim, "float64")
            w_rows = Rows(w_real, offsets=partition.box_offsets)
            zero = np.float64(0.0)
            if dim == 1:
                fn(tabs[0], w_rows, partition.box_pids, self.mode_axes[0], zero, q_c)
            elif dim == 2:
                fn(
                    tabs[0],
                    tabs[1],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    zero,
                    q_c,
                )
            else:
                fn(
                    tabs[0],
                    tabs[1],
                    tabs[2],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    self.mode_axes[2],
                    zero,
                    q_c,
                )
            return q_c

        _, cla = _require_pyopencl()
        dt = np.dtype(np.float64)
        offs_dev = to_cl(self.queue, partition.box_offsets)
        q_dev = cla.empty(self.queue, (nb, nq), dtype=dt)
        args: dict[str, Any] = {
            "pts_x": Rows(
                to_cl(self.queue, partition.pts_axes[0]), offsets=offs_dev
            ),
            "weights": Rows(to_cl(self.queue, w_real), offsets=offs_dev),
            "box_centers": to_cl(self.queue, partition.box_centers),
            "mode_ix": to_cl(self.queue, self.mode_axes[0]),
            "inv_half_h": np.float64(inv_hh),
            "q_out": q_dev,
        }
        if dim >= 2:
            args["pts_y"] = Rows(
                to_cl(self.queue, partition.pts_axes[1]), offsets=offs_dev
            )
            args["mode_iy"] = to_cl(self.queue, self.mode_axes[1])
        if dim == 3:
            args["pts_z"] = Rows(
                to_cl(self.queue, partition.pts_axes[2]), offsets=offs_dev
            )
            args["mode_iz"] = to_cl(self.queue, self.mode_axes[2])
        evt = launch_opencl_2d(
            lambda tk, wg=32, owg=1: unified_anterpolate_schedule(
                dim, self.q_far, tk, wg, owg
            ),
            self.queue,
            self.transform,
            nq,
            nb,
            dt,
            args,
        )
        evt.wait()
        return np.asarray(to_host(self.queue, q_dev), dtype=np.float64)

    def _run_interp_far(
        self,
        partition: BoxPartition,
        w_real: np.ndarray,
        u_c: np.ndarray,
        cheb_tables: tuple[np.ndarray, ...] | None = None,
    ) -> np.ndarray:
        """Interpolate full ``q_far^d`` Chebyshev far-field potentials to points."""
        dim = self.dim
        n_pts = len(w_real)
        inv_hh = 2.0 / partition.h
        pot = np.empty(n_pts, dtype=np.float64)
        if self.backend == "loopty-c":
            tabs = (
                build_cheb_tables_c(partition, self.q_far)
                if cheb_tables is None
                else cheb_tables
            )
            fn = compile_interpolate_tab_c(dim, "float64")
            w_rows = Rows(w_real, offsets=partition.box_offsets)
            p_rows = Rows(pot, offsets=partition.box_offsets)
            u_contig = np.ascontiguousarray(u_c, dtype=np.float64)
            kz = np.float64(0.0)
            if dim == 1:
                fn(
                    tabs[0],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    kz,
                    u_contig,
                    p_rows,
                )
            elif dim == 2:
                fn(
                    tabs[0],
                    tabs[1],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    kz,
                    u_contig,
                    p_rows,
                )
            else:
                fn(
                    tabs[0],
                    tabs[1],
                    tabs[2],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    self.mode_axes[2],
                    kz,
                    u_contig,
                    p_rows,
                )
            return pot

        u_c_t = np.ascontiguousarray(u_c.T, dtype=np.float64)
        c_axes = [
            np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
            for a in range(dim)
        ]

        _, cla = _require_pyopencl()
        dt = np.dtype(np.float64)
        offs_dev = to_cl(self.queue, partition.box_offsets)
        pot_dev = cla.empty(self.queue, (n_pts,), dtype=dt)
        args: dict[str, Any] = {
            "pts_x": Rows(
                to_cl(self.queue, partition.pts_axes[0]), offsets=offs_dev
            ),
            "weights": Rows(to_cl(self.queue, w_real), offsets=offs_dev),
            "box_cx": to_cl(self.queue, c_axes[0]),
            "mode_ix": to_cl(self.queue, self.mode_axes[0]),
            "inv_half_h": np.float64(inv_hh),
            "k_smooth_zero": np.float64(0.0),
            "u_modes_t": to_cl(self.queue, u_c_t),
            "pot_out": Rows(pot_dev, offsets=offs_dev),
        }
        if dim >= 2:
            args["pts_y"] = Rows(
                to_cl(self.queue, partition.pts_axes[1]), offsets=offs_dev
            )
            args["box_cy"] = to_cl(self.queue, c_axes[1])
            args["mode_iy"] = to_cl(self.queue, self.mode_axes[1])
        if dim == 3:
            args["pts_z"] = Rows(
                to_cl(self.queue, partition.pts_axes[2]), offsets=offs_dev
            )
            args["box_cz"] = to_cl(self.queue, c_axes[2])
            args["mode_iz"] = to_cl(self.queue, self.mode_axes[2])
        tk = "cpu" if self.transform == "auto" else self.transform
        evt = launch_opencl_1d(
            unified_interpolate_schedule(dim, self.q_far, transform=tk),
            self.queue,
            dt,
            args,
        )
        evt.wait()
        return np.asarray(to_host(self.queue, pot_dev), dtype=np.float64)

    def _run_gemm(self, mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
        """Apply transfer GEMM via ``loopty-c`` or ``opencl``."""
        m_rows, _ = mat_a.shape
        _, n_cols = mat_b.shape
        if self.backend == "loopty-c":
            out = np.empty((m_rows, n_cols), dtype=np.float64)
            compile_dense_gemm_c("float64")(mat_a, mat_b, out)
            return out
        _, cla = _require_pyopencl()
        c_dev = cla.empty(self.queue, (m_rows, n_cols), dtype=np.float64)
        evt = launch_opencl_2d(
            unified_dense_gemm_schedule,
            self.queue,
            self.transform,
            n_cols,
            m_rows,
            np.dtype(np.float64),
            {
                "mat_a": to_cl(self.queue, mat_a),
                "mat_b": to_cl(self.queue, mat_b),
                "mat_c": c_dev,
            },
        )
        evt.wait()
        return np.asarray(to_host(self.queue, c_dev), dtype=np.float64)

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
        n_q = self.n_q_far
        n_t = len(self.leaf_flat)
        src_flat = np.zeros(self.n_vol_dofs, dtype=dtype)
        if all_dense_contig:
            src_flat.reshape(n_t, n_q)[:] = q_gl_chan[valid_oct]
        else:
            for ti, oi in zip(valid_t, valid_oct, strict=False):
                s0 = int(self.leaf_src_starts[ti])
                src_flat[s0 : s0 + n_q] = q_gl_chan[oi]

        if self.backend == "loopty-c":
            src_arg: Any = src_flat
        else:
            _, cla = _require_pyopencl()
            src_arg = cla.to_device(self.queue, src_flat)
        ad = self.engine.traversal
        mp, _ = self.engine.form_multipoles(
            ad.level_start_source_box_nrs, ad.source_boxes, (src_arg,)
        )
        mp, _ = self.engine.coarsen_multipoles(
            ad.level_start_source_parent_box_nrs, ad.source_parent_boxes, mp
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
                self.evaluate(
                    partition, np.ascontiguousarray(weights_sorted[:, r])
                )[0]
                for r in range(weights_sorted.shape[1])
            ]
            return (
                np.ascontiguousarray(np.column_stack(cols)),
                (time.perf_counter() - t0) * 1e3,
            )
        if self.far_field_p2m_mode == "recurrence":
            return self._evaluate_recurrence(partition, weights_sorted)
        t0 = time.perf_counter()
        is_cplx_k = self.engine.is_complex
        is_cplx_w = bool(np.iscomplexobj(weights_sorted))
        is_cplx = is_cplx_k or is_cplx_w

        w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
        far_tabs = (
            build_cheb_tables_c(partition, self.q_far)
            if self.backend == "loopty-c"
            else None
        )
        q_c_re = self._run_anterp_far(partition, w_re, cheb_tables=far_tabs)
        q_gl_re = self._run_gemm(q_c_re, self.m_c2g_t)
        q_gl_im: np.ndarray | None = None
        if is_cplx_w:
            w_im = np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64)
            q_c_im = self._run_anterp_far(partition, w_im, cheb_tables=far_tabs)
            q_gl_im = self._run_gemm(q_c_im, self.m_c2g_t)

        # Map partition boxes -> TaylorM2L leaf array
        n_side = partition.n_side
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)], dtype=np.int64
        )
        oct_flat = partition.box_ijk.astype(np.int64) @ strides
        oct_lookup = {int(f): i for i, f in enumerate(oct_flat)}
        t_to_oct = np.array(
            [oct_lookup.get(int(f), -1) for f in self.leaf_flat], dtype=np.int32
        )

        n_q = self.n_q_far
        valid = t_to_oct >= 0
        valid_t = np.where(valid)[0]
        valid_oct = t_to_oct[valid]
        all_dense_contig = bool(
            len(valid_t) == len(t_to_oct)
            and np.all(self.leaf_src_starts == np.arange(len(t_to_oct)) * n_q)
        )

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
                all_dense_contig,
                np.complex128,
            )
        else:
            u_gl_re = self._eval_far_gl_channel(
                q_gl_re,
                partition.n_boxes,
                valid_t,
                valid_oct,
                all_dense_contig,
                np.float64,
            )
            if q_gl_im is not None:
                u_gl_im = self._eval_far_gl_channel(
                    q_gl_im,
                    partition.n_boxes,
                    valid_t,
                    valid_oct,
                    all_dense_contig,
                    np.float64,
                )
                u_gl = u_gl_re + 1j * u_gl_im
            else:
                u_gl = u_gl_re

        u_c_re = self._run_gemm(np.ascontiguousarray(np.real(u_gl)), self.m_g2c_t)
        pot_re = self._run_interp_far(partition, w_re, u_c_re, cheb_tables=far_tabs)
        if is_cplx:
            u_c_im = self._run_gemm(
                np.ascontiguousarray(np.imag(u_gl)), self.m_g2c_t
            )
            pot_im = self._run_interp_far(
                partition, w_re, u_c_im, cheb_tables=far_tabs
            )
            pot_far: np.ndarray = pot_re + 1j * pot_im
        else:
            pot_far = pot_re

        return pot_far, (time.perf_counter() - t0) * 1e3
