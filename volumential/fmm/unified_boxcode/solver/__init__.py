# SPDX-License-Identifier: MIT
"""Unified 1D/2D/3D Box-Code Engine and far-field bridges."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import CPUBackend, native_c_available
from volumential.fmm import pde_recurrence as _pr
from volumential.fmm.unified_boxcode import proxy_list1 as _pl1, windows as _w
from volumential.fmm.unified_boxcode.kernels import _require_pyopencl
from volumential.fmm.unified_boxcode.proxy_list1 import BoxPartition, List1Mode
from volumential.fmm.unified_boxcode.windows import KernelKind, WindowKind


if TYPE_CHECKING:
    import pyopencl as cl

BackendChoice = Literal["auto", "opencl", "loopty-c"]
M2LModeChoice = Literal["auto", "monomial_exp", "svd"]
FarFieldP2MMode = Literal["proxy", "recurrence"]
_f64 = lambda a: np.ascontiguousarray(a, np.float64)  # noqa: E731
_REC_FUNCS = {
    (3, "laplace"): (_pr.p2m_laplace_3d, _pr.l2p_laplace_3d, False, True),
    (3, "yukawa"): (_pr.p2m_yukawa_3d, _pr.l2p_yukawa_3d, True, True),
    (3, "helmholtz"): (_pr.p2m_helmholtz_3d, _pr.l2p_helmholtz_3d, True, True),
    (2, "laplace"): (_pr.p2m_laplace_2d, _pr.l2p_laplace_2d, False, False),
    (2, "helmholtz"): (_pr.p2m_helmholtz_2d, _pr.l2p_helmholtz_2d, True, False),
}
@dataclass(frozen=True)
class UnifiedBoxCodeResult:
    """Result container returned by :class:`UnifiedBoxCodeSolver`."""
    potential: np.ndarray
    list1_mode_used: Literal["proxy_windowed", "direct_p2p"]
    backend_used: CPUBackend
    timing_ms: dict[str, float]
    metrics: dict[str, Any]
def _gl_nodes_nd(dim: int, q_far: int) -> np.ndarray:
    return _f64(np.stack([g.ravel() for g in np.meshgrid(
        *([leggauss(int(q_far))[0]] * dim), indexing="ij"
    )], -1))
def _cheb_to_gl_transfer_matrix(
    xi_gl: np.ndarray, dim: int, q: int
) -> tuple[np.ndarray, np.ndarray]:
    modes = np.stack([g.ravel() for g in np.meshgrid(
        *([np.arange(q)] * dim), indexing="ij"
    )], -1).astype(np.int32)
    ks = np.arange(q)
    v_nd = np.prod([
        np.cos(np.outer(np.arccos(np.clip(xi_gl[:, a], -1.0, 1.0)), ks))[
            :, modes[:, a]
        ] for a in range(dim)
    ], 0)
    return _f64(np.linalg.inv(v_nd).T), modes
def _map_box_flat(
    part: BoxPartition, lflat: np.ndarray, starts: np.ndarray, n_q: int
) -> tuple[np.ndarray, np.ndarray, bool]:
    st = _pl1._grid_strides(part.n_side, part.dim)
    om = {int(f): i for i, f in enumerate(part.box_ijk.astype(int) @ st)}
    t2o = np.array([om.get(int(f), -1) for f in lflat], np.int32)
    vt = np.where(t2o >= 0)[0]
    return vt, t2o[vt], bool(
        len(vt) == len(t2o) and np.all(starts == np.arange(len(t2o)) * n_q)
    )
def _eval_native_cpu_gl_far(
    part: BoxPartition, xi_gl: np.ndarray, q_gl: np.ndarray, *,
    kernel_type: KernelKind, param: float, dtype: Any,
) -> np.ndarray:
    n_ch, nb, nq = q_gl.shape
    dim, x_gl = part.dim, part.box_centers[:, None] + (0.5 * part.h) * xi_gl[None]
    ijk, q_t = part.box_ijk, np.ascontiguousarray(np.moveaxis(q_gl, 0, -1))
    u_t = np.zeros((nb, nq, n_ch), dtype=dtype)
    for bt in range(nb):
        if (far := np.flatnonzero(np.max(np.abs(ijk - ijk[bt]), 1) >= 2)).size:
            d = np.linalg.norm(
                x_gl[bt][:, None] - x_gl[far].reshape(-1, dim)[None], axis=-1
            )
            u_t[bt] = _w.eval_free_space_kernel(
                d, dim=dim, kernel_type=kernel_type, param=param
            ) @ q_t[far].reshape(-1, n_ch)
    return np.ascontiguousarray(np.moveaxis(u_t, -1, 0))
def _build_taylor_engine(
    queue: cl.CommandQueue, tree_or_plan: Any, *, quad_order: int, tol: float,
    m2l_mode: Any, precision: Any, kernel_type: KernelKind, kappa: float,
    helmholtz_k: float, backend: CPUBackend, near_field_table: Any = None,
    pde_conforming: bool | None = False, basis: Any = "auto", caller: str = "",
) -> Any:
    try:
        from volumential.fmm.taylor_m2l import (
            TaylorM2LConfig,
            TaylorM2LFarFieldEngine,
        )
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            f"(required by {caller or 'TaylorM2LFarFieldEngine'})."
        ) from exc
    kw: dict[str, Any] = {
        "tol": tol, "m2l_mode": m2l_mode, "precision": precision,
        "kernel_type": kernel_type, "kappa": kappa, "helmholtz_k": helmholtz_k,
        "backend": backend, "use_native_c": (backend == "loopty-c"), "basis": basis,
        **({} if pde_conforming is None else {"pde_conforming": pde_conforming}),
    }
    return TaylorM2LFarFieldEngine(
        queue, tree_or_plan, quad_order=int(quad_order),
        near_field_table=near_field_table, config=TaylorM2LConfig(**kw),
        dtype=np.complex128 if kernel_type == "helmholtz" else np.float64,
    )
def _run_taylor_m2m_m2l_l2l(eng: Any, mpoles: Any) -> Any:
    ad = eng.traversal
    ls, tb = (ad.level_start_target_or_target_parent_box_nrs,
              ad.target_or_target_parent_boxes)
    mp = eng.coarsen_multipoles(
        ad.level_start_source_parent_box_nrs, ad.source_parent_boxes, mpoles
    )[0]
    return eng.refine_locals(
        ls, tb, eng.multipole_to_local(ls, tb, None, None, mp)[0]
    )[0]
def _taylor_leaf_info(
    queue: cl.CommandQueue, eng: Any, part: BoxPartition, q_far: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    dim, h, ns, nq, tree = (
        part.dim, part.h, part.n_side, int(q_far**part.dim), eng.tree
    )
    tc = np.asarray(to_host(queue, tree.box_centers), float)
    tc = tc.T if (tc.ndim == 2 and tc.shape[0] == dim) else (
        tc[:, None] if tc.ndim == 1 else tc
    )
    lb = np.asarray(to_host(queue, eng.traversal.target_boxes), np.int32)
    lc = tc[lb]
    lflat = (np.clip(np.floor(lc / h).astype(np.int64), 0, ns - 1)
             @ _pl1._grid_strides(ns, dim))
    lstarts = np.asarray(to_host(queue, tree.box_source_starts), np.int64)[lb]
    s0 = int(lstarts[0])
    sc = np.column_stack([
        np.asarray(to_host(queue, tree.sources[a]), float)[s0 : s0 + nq]
        for a in range(dim)
    ])
    return lb, lflat, lstarts, 2.0 * (sc - lc[0][None]) / h, int(tree.nsources)
def _leaf_transfer_3d(
    oct_a: np.ndarray, vol_a: np.ndarray, vt: np.ndarray, vo: np.ndarray,
    starts: np.ndarray, n_q: int, all_d: bool, *, to_vol: bool,
) -> None:
    if all_d:
        v3 = vol_a.reshape(oct_a.shape[0], len(vt), n_q)
        if to_vol:
            v3[:] = oct_a[:, vo, :]
        else:
            oct_a[:, vo, :] = v3
        return
    for ti, oi in zip(vt, vo, strict=False):
        s = slice(int(starts[ti]), int(starts[ti]) + n_q)
        if to_vol:
            vol_a[:, s] = oct_a[:, oi, :]
        else:
            oct_a[:, oi, :] = vol_a[:, s]
class _FarFieldBridgeBase:
    def _init_cheb_transfer(
        self, part: BoxPartition, q_far: int, kernel_type: KernelKind,
        xi_gl: np.ndarray, *, backend: CPUBackend = "loopty-c",
        transform: str = "cpu", queue: cl.CommandQueue | None = None,
    ) -> np.ndarray:
        self.dim, self.level = part.dim, part.level
        self.q_far, self.n_q_far = int(q_far), int(q_far**part.dim)
        self.kernel_type: KernelKind = kernel_type
        self.is_complex_kernel = kernel_type == "helmholtz"
        self.backend: CPUBackend = backend
        self.transform, self.queue = transform, queue
        m_c2g, modes = _cheb_to_gl_transfer_matrix(xi_gl, self.dim, self.q_far)
        self.m_c2g_t, self.m_g2c_t = _f64(m_c2g.T), _f64(m_c2g)
        self.mode_axes = tuple(
            np.ascontiguousarray(modes[:, a], np.int32) for a in range(self.dim)
        )
        return modes
    def _gemm(self, arr: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
        nc, nb, nq = arr.shape
        return _pl1._run_gemm_dense(
            arr.reshape(nc * nb, nq), mat_b,
            backend=self.backend, queue=self.queue, transform=self.transform,
        ).reshape(nc, nb, mat_b.shape[1])
    def _to_gl(
        self, part: BoxPartition, w_r: np.ndarray,
        tabs: tuple[np.ndarray, ...] | None,
    ) -> np.ndarray:
        return self._gemm(np.stack([
            _pl1._run_cheb_mode_op(
                part, self.mode_axes, self.q_far, _f64(w_r[:, c]),
                backend=self.backend, queue=self.queue, transform=self.transform,
                cheb_tables=tabs,
            ) for c in range(w_r.shape[1])
        ]), self.m_c2g_t)
    def _to_cheb(self, u_gl: np.ndarray) -> np.ndarray:
        return _pl1._apply_complex_linear(
            u_gl, lambda a: self._gemm(a, self.m_g2c_t)
        )
    def _eval_gl_far(
        self, part: BoxPartition, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        raise NotImplementedError
    def _eval_modes_with_tabs(
        self, part: BoxPartition, w_s: np.ndarray,
        tabs: tuple[np.ndarray, ...] | None,
    ) -> np.ndarray:
        w = w_s[:, None] if w_s.ndim == 1 else w_s
        if self.is_complex_kernel:
            qg = _pl1._apply_complex_linear(w, lambda r: self._to_gl(part, r, tabs))
            return self._to_cheb(self._eval_gl_far(
                part, qg.astype(np.complex128, copy=False), np.complex128
            ))
        return _pl1._apply_complex_linear(w, lambda r: self._to_cheb(
            self._eval_gl_far(part, self._to_gl(part, r, tabs), np.float64)
        ))
    def _eval_values_with_tabs(
        self, part: BoxPartition, w_s: np.ndarray,
        tabs: tuple[np.ndarray, ...] | None,
    ) -> tuple[np.ndarray, float]:
        t0, uc = time.perf_counter(), self._eval_modes_with_tabs(part, w_s, tabs)
        w0 = np.zeros(len(part.pts_sorted))
        pot = _pl1._apply_complex_linear(
            uc, lambda ur: np.column_stack([
                _pl1._run_cheb_mode_op(
                    part, self.mode_axes, self.q_far, w0, u_m=ur[c],
                    backend=self.backend, queue=self.queue, transform=self.transform,
                    cheb_tables=tabs,
                ) for c in range(ur.shape[0])
            ]),
        )
        return np.ascontiguousarray(
            pot[:, 0] if w_s.ndim == 1 else pot
        ), (time.perf_counter() - t0) * 1e3
    def _eval_taylor_gl_far(
        self, queue: cl.CommandQueue, eng: Any, q_gl: np.ndarray, dtype: Any,
        vt: np.ndarray, vo: np.ndarray, starts: np.ndarray, n_vol: int,
        all_d: bool, *, use_batch: bool = False,
    ) -> np.ndarray:
        nc, nb, nq = q_gl.shape
        src = np.zeros((nc, n_vol), dtype=dtype)
        _leaf_transfer_3d(q_gl, src, vt, vo, starts, nq, all_d, to_vol=True)
        if use_batch and nc > 1 and not (
            eng.m2l_mode == "monomial_exp" and eng.basis_kind == "legendre"
        ):
            pot_b = eng.solve_batch(
                src, src, rhs_axis=0, reorder_sources=False,
                reorder_potentials=False, exclude_list1=True,
            )
        else:
            ad = eng.traversal
            def _pass(sa: Any) -> np.ndarray:
                mp = eng.form_multipoles(
                    ad.level_start_source_box_nrs, ad.source_boxes, (sa,)
                )[0]
                pt = eng.eval_locals(
                    ad.level_start_target_box_nrs, ad.target_boxes,
                    _run_taylor_m2m_m2l_l2l(eng, mp),
                )[0]
                return np.asarray(to_host(queue, pt[0]), dtype=dtype)
            pot_b = np.stack([_pass(
                src[c] if (self.backend == "loopty-c" or use_batch)
                else _require_pyopencl()[1].to_device(queue, src[c])
            ) for c in range(nc)])
        u_gl = np.zeros((nc, nb, nq), dtype=dtype)
        _leaf_transfer_3d(u_gl, pot_b, vt, vo, starts, nq, all_d, to_vol=False)
        return u_gl
class _NativeCPUFarFieldBridge(_FarFieldBridgeBase):
    def __init__(
        self, part: BoxPartition, *, q_far: int, config: UnifiedBoxCodeConfig
    ) -> None:
        self.kernel_param, self.xi_gl = (
            config.kernel_param, _gl_nodes_nd(part.dim, q_far)
        )
        self._init_cheb_transfer(part, q_far, config.kernel_type, self.xi_gl)
    def _eval_gl_far(
        self, part: BoxPartition, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        return _eval_native_cpu_gl_far(
            part, self.xi_gl, q_gl, kernel_type=self.kernel_type,
            param=self.kernel_param, dtype=dtype,
        )
    def evaluate(
        self, part: BoxPartition, w_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate exact List-2+ far field on *part* purely on CPU."""
        return self._eval_values_with_tabs(
            part, w_sorted, _pl1.build_cheb_tables_c(part, self.q_far)
        )
class _TaylorFarFieldBridge(_FarFieldBridgeBase):
    def __init__(
        self, queue: cl.CommandQueue, part: BoxPartition, *,
        q_far: int, config: UnifiedBoxCodeConfig,
    ) -> None:
        self.far_field_p2m_mode: FarFieldP2MMode = config.far_field_p2m_mode
        self.kernel_param, w = config.kernel_param, part.domain_width
        is_rec = self.far_field_p2m_mode == "recurrence"
        qf = 2 if is_rec else int(q_far)
        if part.dim == 1:
            try:
                from volumential.fmm.taylor_m2l import build_1d_dyadic_plan
            except ImportError as exc:
                raise ImportError(
                    "Install volumential[gpu] for OpenCL support "
                    "(required by TaylorM2LFarFieldEngine far-field bridge)."
                ) from exc
            tp: Any = build_1d_dyadic_plan(
                queue, quad_order=qf, level=part.level, a=0.0, b=w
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
            mesh = (MeshGen2D if part.dim == 2 else MeshGen3D)(
                qf, part.level + 1, a=cast(Any, 0.0), b=cast(Any, w), queue=queue
            )
            tp = build_particle_tree_from_box_tree(
                PyOpenCLArrayContext(queue), mesh.boxtree, mesh.get_q_points()
            )
        self.engine = _build_taylor_engine(
            queue, tp, quad_order=qf, tol=config.tol, m2l_mode=config.m2l_mode,
            precision=config.precision, kernel_type=config.kernel_type,
            kappa=config.kappa, helmholtz_k=config.helmholtz_k,
            backend=config.effective_backend,
            basis="recurrence" if is_rec else "auto",
            caller="TaylorM2LFarFieldEngine far-field bridge",
        )
        self.tree = self.engine.tree
        (self.leaf_boxes, self.leaf_flat, self.leaf_src_starts, xi_gl,
         self.n_vol_dofs) = _taylor_leaf_info(queue, self.engine, part, qf)
        self.full_modes = self._init_cheb_transfer(
            part, qf, config.kernel_type, xi_gl, backend=config.effective_backend,
            transform=config.transform, queue=queue,
        )
        self.leaf_local_ids = np.ascontiguousarray(
            self.leaf_boxes - int(self.engine._level_start_box_nrs[self.level]),
            np.int32,
        )
        self._rec_diag_scale = (
            self._build_recurrence_diag_scale(part.h) if is_rec else None
        )
    def _build_recurrence_diag_scale(self, h: float) -> np.ndarray:
        from volumential.fmm.taylor_m2l import R_CUBE_CIRCUM, SO3BasisSpec
        bas = self.engine.basis_for_level(self.level)
        if not isinstance(bas, SO3BasisSpec):
            return np.ones(bas.n_modes)
        sc, ratio = np.empty(bas.n_modes), 1.0
        alpha = abs(float(self.kernel_param)) * R_CUBE_CIRCUM * float(h)
        is_b = self.kernel_type in ("yukawa", "helmholtz") and bas.param_b > 1e-14
        for ell in range(bas.order + 1):
            ratio = ratio * (alpha / (2 * ell + 1)) if (is_b and ell > 0) else ratio
            rad = float(bas.radial_c0[ell]) * (ratio if is_b else 1.0)
            nl, base = math.sqrt((2 * ell + 1) / (4.0 * math.pi)), ell * ell
            sc[base] = rad * nl
            for m in range(1, ell + 1):
                sc[base + 2 * m - 1] = sc[base + 2 * m] = (
                    rad * (nl if (m & 1) == 0 else -nl)
                )
        return _f64(sc)
    def _run_scattered_op(
        self, part: BoxPartition, data: np.ndarray, *, is_p2m: bool
    ) -> np.ndarray:
        p, st, en = (self.engine.order_for_level(self.level),
                     part.box_offsets[:-1].astype(np.int64),
                     part.box_offsets[1:].astype(np.int64))
        pts, ctrs = _f64(part.pts_sorted), _f64(part.box_centers)
        rp = 0.5 * math.sqrt(float(self.dim)) * part.h
        assert self._rec_diag_scale is not None
        arr = _f64(data if is_p2m else data * self._rec_diag_scale[None])
        bk: Literal["loopty-c", "numpy"] = (
            "loopty-c" if self.backend == "loopty-c" else "numpy"
        )
        if (ent := _REC_FUNCS.get((self.dim, self.kernel_type))) is not None:
            fn = ent[0] if is_p2m else ent[1]
            args: list[Any] = [st, en, ctrs, np.full(part.n_boxes, rp), pts, arr, p]
            if ent[2]:
                args.append(self.kernel_param)
            out = _f64(fn(*args, backend=bk,
                          **({"normalization": "schmidt"} if ent[3] else {})))
        else:
            out = np.zeros((part.n_boxes, 2 * p + 1) if is_p2m else (len(pts),))
            for b in range(part.n_boxes):
                if (e0 := int(en[b])) > (s0 := int(st[b])):
                    phi = cast(np.ndarray, _pr.eval_yukawa_2d(
                        pts[s0:e0] - ctrs[b], p, self.kernel_param, radius=rp
                    ))
                    out[b if is_p2m else slice(s0, e0)] = (
                        arr[s0:e0] @ phi if is_p2m else phi @ arr[b]
                    )
        return _f64(out * self._rec_diag_scale[None]) if is_p2m else out
    def _eval_recurrence_chan(
        self, mp_re: np.ndarray, mp_im: np.ndarray | None, nb: int,
        vt: np.ndarray, vo: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        eng, lv = self.engine, self.level
        dtw, mp = eng.work_dtype, eng.multipole_expansion_zeros()
        lids, nm = self.leaf_local_ids[vt], eng.n_modes_for_level(lv)
        nlb = int(eng._level_start_box_nrs[lv + 1] - eng._level_start_box_nrs[lv])
        pairs = ((mp[lv].re, mp_re), (mp[lv].im, mp_im)) if eng.is_complex else (
            (mp[lv], mp_re),
        )
        for dst, src in pairs:
            buf = np.zeros((nlb, nm), dtype=dtw)
            if src is not None:
                buf[lids] = src[vo].astype(dtw, copy=False)
            if eng._use_native_c:
                dst[:] = buf
            else:
                dst.set(buf, queue=self.queue)
        loc, lr = _run_taylor_m2m_m2l_l2l(eng, mp), np.zeros((nb, nm))
        if eng.is_complex:
            li = np.zeros((nb, nm))
            lr[vo] = np.asarray(to_host(self.queue, loc[lv].re))[lids]
            li[vo] = np.asarray(to_host(self.queue, loc[lv].im))[lids]
            return lr, li
        lr[vo] = np.asarray(to_host(self.queue, loc[lv]))[lids]
        return lr, None
    def _eval_gl_far(
        self, part: BoxPartition, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        assert self.queue is not None
        vt, vo, all_d = _map_box_flat(
            part, self.leaf_flat, self.leaf_src_starts, self.n_q_far
        )
        return self._eval_taylor_gl_far(
            self.queue, self.engine, q_gl, dtype, vt, vo, self.leaf_src_starts,
            self.n_vol_dofs, all_d,
        )
    def evaluate(
        self, part: BoxPartition, w_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate exact List-2/3/4 far field on *part* via ``TaylorM2L``."""
        if self.far_field_p2m_mode == "recurrence":
            t0 = time.perf_counter()
            if w_sorted.ndim == 2:
                cols = [self.evaluate(part, np.ascontiguousarray(w_sorted[:, r]))[0]
                        for r in range(w_sorted.shape[1])]
                return np.ascontiguousarray(np.column_stack(cols)), (
                    time.perf_counter() - t0
                ) * 1e3
            vt, vo, _ = _map_box_flat(
                part, self.leaf_flat, self.leaf_src_starts, self.n_q_far
            )
            mpr = self._run_scattered_op(part, np.real(w_sorted), is_p2m=True)
            mpi = (self._run_scattered_op(part, np.imag(w_sorted), is_p2m=True)
                   if np.iscomplexobj(w_sorted) else None)
            if self.engine.is_complex:
                lr, li = self._eval_recurrence_chan(mpr, mpi, part.n_boxes, vt, vo)
                assert li is not None
                pot = (self._run_scattered_op(part, lr, is_p2m=False)
                       + 1j * self._run_scattered_op(part, li, is_p2m=False))
            else:
                def _ev_r(m: np.ndarray) -> np.ndarray:
                    loc = self._eval_recurrence_chan(m, None, part.n_boxes, vt, vo)
                    return self._run_scattered_op(part, loc[0], is_p2m=False)
                pot = _ev_r(mpr) + (1j * _ev_r(mpi) if mpi is not None else 0)
            return pot, (time.perf_counter() - t0) * 1e3
        tabs = (_pl1.build_cheb_tables_c(part, self.q_far)
                if self.backend == "loopty-c" else None)
        return self._eval_values_with_tabs(part, w_sorted, tabs)
def _cfg_post_init(s: Any) -> None:
    for bad, msg in (
        (s.dim not in (1, 2, 3), f"dim must be in (1,2,3), got {s.dim!r}"),
        (not (0.0 < s.tol <= 0.1), f"tol must lie in (0,0.1], {s.tol!r}"),
        (s.r_cut_ratio is not None and not (0.0 < s.r_cut_ratio <= 1.0),
         f"r_cut_ratio must lie in (0, 1], got {s.r_cut_ratio!r}"),
        (not s.exclude_self and s.dim != 1, "exclude_self=False only for dim=1"),
        (s.kernel_type not in _w.VALID_KERNEL_KINDS,
         f"Unsupported kernel_type={s.kernel_type!r}"),
        (s.window_kind not in _w.VALID_WINDOW_KINDS,
         f"Unsupported window_kind={s.window_kind!r}"),
        (s.list1_mode not in _pl1.VALID_LIST1_MODES,
         f"Unsupported list1_mode={s.list1_mode!r}"),
        (s.backend not in ("auto", "opencl", "loopty-c"),
         f"Unsupported backend={s.backend!r}"),
        (s.far_field_p2m_mode not in ("proxy", "recurrence"),
         f"Unsupported far_field_p2m_mode={s.far_field_p2m_mode!r}"),
        (s.far_field_p2m_mode == "recurrence" and s.dim not in (2, 3),
         f"recurrence requires dim in (2, 3), got {s.dim!r}"),
        (s.kernel_type == "yukawa" and s.kappa <= 0.0,
         "kappa must be positive for kernel_type='yukawa'"),
        (s.kernel_type == "helmholtz" and s.helmholtz_k <= 0.0,
         "helmholtz_k must be positive for kernel_type='helmholtz'"),
    ):
        if bad:
            raise ValueError(msg)
@dataclass(frozen=True)
class UnifiedBoxCodeConfig:
    """Configuration for :class:`UnifiedBoxCodeSolver`."""
    dim: int = 3
    tol: float = 1e-6
    kernel_type: KernelKind = "laplace"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    window_kind: WindowKind = "pswf0"
    list1_mode: List1Mode = "auto"
    backend: BackendChoice = "auto"
    m2l_mode: M2LModeChoice = "auto"
    precision: Literal["auto", "fp64", "fp32", "fp16_mixed"] = "auto"
    transform: str = "auto"
    r_cut_ratio: float | None = None
    q_ord: int | None = None
    q_far: int | None = None
    level: int | None = None
    target_leaf_density: int = 64
    sub_div: int = 2
    exclude_self: bool = True
    far_field_p2m_mode: FarFieldP2MMode = "proxy"
    def __post_init__(self) -> None:
        _cfg_post_init(self)
    @property
    def kernel_param(self) -> float:
        """Return active PDE parameter (``kappa``, ``helmholtz_k``, or ``0.0``)."""
        return (float(self.kappa) if self.kernel_type == "yukawa"
                else (float(self.helmholtz_k) if self.kernel_type == "helmholtz"
                      else 0.0))
    @property
    def effective_backend(self) -> CPUBackend:
        """Resolve ``"auto"`` to ``"loopty-c"`` when available, else ``"opencl"``."""
        return (("loopty-c" if native_c_available() else "opencl")
                if self.backend == "auto" else cast(CPUBackend, self.backend))
class UnifiedBoxCodeSolver:
    """Unified 1D/2D/3D Box-Code Engine for point, layer, and volume potentials."""
    def __init__(
        self, queue: cl.CommandQueue | None = None,
        config: UnifiedBoxCodeConfig | None = None,
    ) -> None:
        self.config = UnifiedBoxCodeConfig() if config is None else config
        if self.config.effective_backend == "opencl":
            _require_pyopencl()
            if queue is None:
                raise ValueError(
                    "UnifiedBoxCodeSolver(backend='opencl') requires a queue."
                )
        self.queue = queue
        self._far_bridge_cache: dict[
            tuple[int, int, float], _TaylorFarFieldBridge | _NativeCPUFarFieldBridge
        ] = {}
    def _choose_level(self, n_pts: int) -> int:
        if self.config.level is not None:
            return int(self.config.level)
        leaves = max(1.0, n_pts / max(1, self.config.target_leaf_density))
        return max(2, min(6, round(math.log(leaves, 1 << self.config.dim))))
    def _get_far_bridge(
        self, part: BoxPartition, q_far: int
    ) -> _TaylorFarFieldBridge | _NativeCPUFarFieldBridge:
        key = (part.level, int(q_far), round(part.domain_width, 12))
        if key not in self._far_bridge_cache:
            self._far_bridge_cache[key] = (
                _NativeCPUFarFieldBridge(part, q_far=q_far, config=self.config)
                if self.queue is None else _TaylorFarFieldBridge(
                    self.queue, part, q_far=q_far, config=self.config
                )
            )
        return self._far_bridge_cache[key]
    def solve_points(
        self, points: np.ndarray, weights: np.ndarray
    ) -> UnifiedBoxCodeResult:
        """Evaluate the discrete point-cloud potential :math:`u(\\mathbf{x}_i)`."""
        t_all, cfg = time.perf_counter(), self.config
        pts, w = np.asarray(points, float), np.asarray(weights)
        pts = pts[:, None] if (pts.ndim == 1 and cfg.dim == 1) else pts
        if pts.ndim != 2 or pts.shape[1] != cfg.dim:
            raise ValueError(f"Expected points (n, {cfg.dim}), got {pts.shape}")
        if w.ndim not in (1, 2) or w.shape[0] != len(pts):
            raise ValueError(f"Expected weights ({len(pts)},[K]), got {w.shape}")
        is_m, bk = w.ndim == 2, cfg.effective_backend
        nr, is_c = (int(w.shape[1]) if is_m else 1), (
            cfg.kernel_type == "helmholtz" or bool(np.iscomplexobj(w))
        )
        z_dt = np.complex128 if is_c else float
        def _mk_m(lv: int, nb: int, ad: float, qf: int) -> dict[str, Any]:
            return {"dim": cfg.dim, "n_pts": len(pts), "n_rhs": nr, "level": lv,
                    "n_boxes": nb, "avg_leaf_density": ad, "q_far": qf,
                    "far_field_p2m_mode": cfg.far_field_p2m_mode}
        if not len(pts):
            em: Literal["proxy_windowed", "direct_p2p"] = (
                "proxy_windowed" if cfg.list1_mode == "proxy_windowed"
                else "direct_p2p"
            )
            return UnifiedBoxCodeResult(
                np.zeros((0, nr) if is_m else (0,), z_dt), em, bk,
                {"partition_ms": 0.0, "far_field_ms": 0.0, "total_list1_ms": 0.0,
                 "total_ms": (time.perf_counter() - t_all) * 1e3},
                _mk_m(0 if cfg.level is None else int(cfg.level), 0, 0.0,
                      0 if cfg.q_far is None else int(cfg.q_far)),
            )
        level, t_p0 = self._choose_level(len(pts)), time.perf_counter()
        _, _, part = _pl1._shifted_box_partition(pts, level)
        part_ms, ws, param = ((time.perf_counter() - t_p0) * 1e3,
                              np.ascontiguousarray(w[part.order]), cfg.kernel_param)
        sel = _w.select_window_parameters(
            cfg.dim, cfg.tol, kernel_type=cfg.kernel_type,
            param_h=abs(param) * part.h, window_kind=cfg.window_kind,
        )
        qf = sel.q_far if cfg.q_far is None else int(cfg.q_far)
        if cfg.list1_mode == "auto":
            mode = _pl1.select_list1_mode(
                cfg.dim, part.avg_leaf_density, cfg.tol,
                kernel_type=cfg.kernel_type, n_rhs=nr,
            )
            eq = sel.q_ord if cfg.q_ord is None else cfg.q_ord
            if mode == "proxy_windowed" and (
                eq**cfg.dim > _pl1.MAX_PROXY_NODAL_POINTS
            ):
                mode = "direct_p2p"
        else:
            mode = cast(Literal["proxy_windowed", "direct_p2p"], cfg.list1_mode)
        pfar, far_ms = (
            self._get_far_bridge(part, qf).evaluate(part, ws) if level >= 2
            else (np.zeros((len(pts), nr) if is_m else (len(pts),), z_dt), 0.0)
        )
        prec: Literal["fp64", "fp32"] = "fp32" if cfg.precision == "fp32" else "fp64"
        timing = {"partition_ms": part_ms, "far_field_ms": far_ms}
        metrics = _mk_m(level, part.n_boxes, part.avg_leaf_density, qf)
        if mode == "proxy_windowed":
            plan = _pl1.build_proxy_list1_plan(
                part, tol=cfg.tol, kernel_type=cfg.kernel_type, param=param,
                window_kind=cfg.window_kind, r_cut_ratio=cfg.r_cut_ratio,
                q_ord=cfg.q_ord, sub_div=cfg.sub_div,
            )
            pl1, st = _pl1.apply_proxy_list1(
                part, plan, ws, backend=bk, queue=self.queue,
                transform=cfg.transform, exclude_self=cfg.exclude_self,
                precision=prec,
            )
            timing.update(st, list1_setup_ms=plan.setup_ms)
            metrics.update(
                window_kind=plan.window.window_kind, q_ord=plan.q_ord,
                n_ball_modes=len(plan.modes), r_cut=plan.r_cut,
                r_cut_ratio=plan.r_cut / part.h, horner_err=plan.window.horner_err,
            )
        else:
            pl1, timing["total_list1_ms"] = _pl1.apply_direct_list1(
                part, ws, kernel_type=cfg.kernel_type, param=param,
                backend=bk, queue=self.queue, transform=cfg.transform,
                precision=prec, exclude_self=cfg.exclude_self, tol=cfg.tol,
            )
        timing["total_ms"] = (time.perf_counter() - t_all) * 1e3
        return UnifiedBoxCodeResult(
            np.ascontiguousarray((pfar + pl1)[part.inv_order]), mode, bk,
            timing, metrics,
        )
    def solve_layer(
        self, nodes: np.ndarray, density: np.ndarray, quad_weights: np.ndarray
    ) -> UnifiedBoxCodeResult:
        """Evaluate a curve (2D) or surface (3D) single-layer potential."""
        d, qw = np.asarray(density), np.asarray(quad_weights)
        res = self.solve_points(nodes, d * qw[:, None] if d.ndim == 2 else d * qw)
        res.metrics["potential_type"] = "layer"
        return res
    def solve_volume(
        self, box_weights: np.ndarray, *, src_func: np.ndarray | None = None,
        points: np.ndarray | None = None, tree: Any = None,
        quad_order: int | None = None, near_field_table: Any = None,
    ) -> UnifiedBoxCodeResult:
        """Evaluate a volume potential through the unified box-code engine."""
        if tree is not None and quad_order is not None:
            if near_field_table is None or self.queue is None:
                raise ValueError(
                    "solve_volume(..., tree, quad_order) requires "
                    "near_field_table and an OpenCL queue."
                )
            t0, cfg = time.perf_counter(), self.config
            bk = cfg.effective_backend
            eng = _build_taylor_engine(
                self.queue, tree, quad_order=int(quad_order), tol=cfg.tol,
                m2l_mode=cfg.m2l_mode, precision=cfg.precision,
                kernel_type=cfg.kernel_type, kappa=cfg.kappa,
                helmholtz_k=cfg.helmholtz_k, backend=bk,
                near_field_table=near_field_table, pde_conforming=None,
                caller="solve_volume(..., tree=..., quad_order=...)",
            )
            wa = np.ascontiguousarray(box_weights)
            fa = np.ones_like(wa) if src_func is None else np.ascontiguousarray(
                src_func
            )
            def _run(wc: np.ndarray, fc: np.ndarray) -> np.ndarray:
                w_a, f_a = ((wc, fc) if bk == "loopty-c" else (
                    _require_pyopencl()[1].to_device(self.queue, wc),
                    _require_pyopencl()[1].to_device(self.queue, fc),
                ))
                return np.asarray(to_host(self.queue, eng.solve(w_a, f_a)))
            pot = (_run(_f64(np.real(wa)), _f64(np.real(fa)))
                   + 1j * _run(_f64(np.imag(wa)), _f64(np.imag(fa)))
                   if (cfg.kernel_type != "helmholtz"
                       and (np.iscomplexobj(wa) or np.iscomplexobj(fa)))
                   else _run(wa, fa))
            return UnifiedBoxCodeResult(
                pot, "proxy_windowed", bk,
                {"total_ms": (time.perf_counter() - t0) * 1e3},
                {"potential_type": "volume_native", "quad_order": int(quad_order)},
            )
        if points is None:
            raise ValueError("solve_volume requires (tree, quad_order) or points")
        res = self.solve_points(points, box_weights)
        res.metrics["potential_type"] = "volume_quadrature"
        return res
def make_unified_boxcode_solver(
    queue: cl.CommandQueue | None = None, **kwargs: Any
) -> UnifiedBoxCodeSolver:
    """Factory creating a configured :class:`UnifiedBoxCodeSolver`."""
    return UnifiedBoxCodeSolver(queue, UnifiedBoxCodeConfig(**kwargs))
__all__ = [
    "BackendChoice", "FarFieldP2MMode", "M2LModeChoice",
    "UnifiedBoxCodeConfig", "UnifiedBoxCodeResult", "UnifiedBoxCodeSolver",
    "make_unified_boxcode_solver",
]
