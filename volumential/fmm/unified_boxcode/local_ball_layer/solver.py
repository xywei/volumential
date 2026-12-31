# SPDX-License-Identifier: MIT
"""Unified Box Code + local-ball layer-potential solver and List-1 evaluators."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from scipy.spatial import KDTree as cKDTree

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode import _local_ball_kernels as _lbk
from volumential.fmm.unified_boxcode.local_ball_layer import (
    far_field as _ff,
    local_ball as _lb,
    meshes as _m,
)
from volumential.fmm.unified_boxcode.local_ball_layer.meshes import (
    CurvePanelMesh2D,
    LayerKernelKind,
    LayerList1Mode,
    PotentialKind,
    SurfacePanelMesh3D,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    MAX_PROXY_NODAL_POINTS,
    BoxPartition,
    ProxyWindowedList1Plan,
    _apply_real_smooth_orbits_mrhs,
    _run_anterp_real,
    apply_direct_list1,
    apply_proxy_list1,
    build_proxy_list1_plan,
    select_list1_mode,
)
from volumential.fmm.unified_boxcode.windows import (
    VALID_WINDOW_KINDS,
    KernelKind,
    WindowKind,
    select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl


def _pack_stokeslet_laplace_channels(
    pts: np.ndarray, f_3d: np.ndarray
) -> np.ndarray:
    """Pack ``(N, dim, K)`` forces into ``(N, (dim + 1) * K)`` Laplace channels."""
    p = np.concatenate([f_3d, np.einsum("na,nar->nr", pts, f_3d)[:, None]], axis=1)
    return np.ascontiguousarray(np.moveaxis(p, 2, 1).reshape(len(pts), -1), float)


def _recombine_stokeslet_from_laplace(
    pts: np.ndarray, vals: np.ndarray, grads: np.ndarray, dim: int, n_rhs: int,
    *, k0: float = 0.0, f_3d: np.ndarray | None = None,
) -> np.ndarray:
    """Recombine ``(N, dim, K)`` Stokeslet velocity from ``(d+1)``-Laplace."""
    v_rk = vals.reshape(len(pts), n_rhs, dim + 1)
    g_rk = grads.reshape(len(pts), dim, n_rhs, dim + 1)
    va = np.moveaxis(v_rk[:, :, :dim], 1, 2)
    if k0 != 0.0 and f_3d is not None:
        va = va - k0 * f_3d
    x_dot_g = np.einsum("nb,narb->nar", pts, g_rk[:, :, :, :dim])
    return np.ascontiguousarray(0.5 * (va - x_dot_g + g_rk[:, :, :, dim]))


def _anterp_smooth_orbits(
    partition: BoxPartition, plan: ProxyWindowedList1Plan, cols: np.ndarray,
    val_tabs: tuple[np.ndarray, ...], part: Literal["re", "im"] = "re",
) -> np.ndarray:
    """Anterpolate ``(N, n_ch)`` real columns and apply smooth List-1 orbits."""
    q_all = np.stack([
        _run_anterp_real(
            partition, plan, np.ascontiguousarray(cols[:, c]),
            backend="loopty-c", queue=None, transform="cpu", cheb_tables=val_tabs,
        )
        for c in range(cols.shape[1])
    ])
    return _apply_real_smooth_orbits_mrhs(
        q_all, plan, part, backend="loopty-c", queue=None, transform="cpu"
    )


def _run_chunk_p2p(
    cg: Any, dim: int, f_3d: np.ndarray, *, u_init: np.ndarray | None = None,
    poly_a: np.ndarray | None = None, poly_b: np.ndarray | None = None,
    r_cut: float = 0.0, eps_r2: float = 1e-28, is_short: bool = False,
    is_laplace: bool = False, dl_kid: int = -1, param: float = 0.0,
) -> np.ndarray:
    """Pack ``(N, n_in, K)`` into chunks, run unified chunk P2P, return output."""
    blk, n_in, n_rhs = cg.blk, int(f_3d.shape[1]), int(f_3d.shape[2])
    ci, li = cg.pt_to_slot // blk, cg.pt_to_slot % blk
    n_out = (
        1 if is_laplace else ((2 if dl_kid == 2 else 1) if dl_kid >= 0 else dim)
    )
    c_xyz = np.ascontiguousarray(np.stack(cg.chunk_axes[:dim], axis=1), np.float64)
    c_src = np.zeros((cg.n_chunks, n_in, n_rhs, blk))
    u_io = (np.zeros if u_init is not None else np.empty)(
        (cg.n_chunks, n_out, n_rhs, blk)
    )
    c_src[ci, :, :, li] = f_3d
    if u_init is not None:
        u_io[ci, :, :, li] = u_init
    inv_4pi = 1.0 / (4.0 * math.pi)
    rc2 = 0.0 if (is_laplace or dl_kid >= 0) else float(r_cut * r_cut)
    inv_rc = 0.0
    if is_laplace:
        fn, inv_pi = _lbk.compile_direct_p2p_2d_laplace_mrhs_c(blk), -inv_4pi
    elif dl_kid >= 0:
        fn, inv_pi = _lbk.compile_direct_p2p_dl_3d_c(dl_kid, blk), inv_4pi
    else:
        inv_rc = (1.0 / (rc2 if dim == 2 else r_cut)) if is_short else 0.0
        inv_pi = inv_4pi if dim == 2 else 0.5 * inv_4pi
        fn = (
            (_lbk.compile_microcore_short_2d_stokeslet_mrhs_c if dim == 2
             else _lbk.compile_microcore_short_3d_stokeslet_mrhs_c)(len(poly_a), blk)
            if (is_short and poly_a is not None)
            else (_lbk.compile_direct_p2p_2d_stokeslet_mrhs_c if dim == 2
                  else _lbk.compile_direct_p2p_3d_stokeslet_mrhs_c)(blk)
        )
    poly_ab = (
        np.ascontiguousarray(np.stack([poly_a, poly_b]), np.float64)
        if (is_short and poly_a is not None and poly_b is not None)
        else np.array([[inv_pi], [float(param)]], dtype=np.float64)
    )
    fn(
        c_xyz, c_src, cg.chunk_nbrs, poly_ab,
        np.float64(rc2), np.float64(inv_rc), np.float64(inv_pi),
        np.float64(0.5), np.float64(eps_r2), np.float64(1.0), np.float64(0.0), u_io,
    )
    return u_io[ci, :, :, li]


def _apply_proxy_stokeslet_list1(
    partition: BoxPartition, plan: ProxyWindowedList1Plan, f_sorted: np.ndarray,
    val_tabs: tuple[np.ndarray, ...], deriv_tabs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    """Evaluate 2D/3D Stokeslet List-1 via ``(d+1)``-Laplace proxy + micro-core."""
    t0, dim, pts = time.perf_counter(), partition.dim, partition.pts_sorted
    is_mrhs = f_sorted.ndim == 3
    f_3d = f_sorted if is_mrhs else f_sorted[:, :, None]
    ch_w = _pack_stokeslet_laplace_channels(pts, f_3d)
    u_modes = _anterp_smooth_orbits(partition, plan, ch_w, val_tabs, "re")
    n_ch = ch_w.shape[1]
    vals, grads = np.empty((len(pts), n_ch)), np.empty((len(pts), dim, n_ch))
    for c in range(n_ch):
        v_c, g_c = _ff._interp_cheb_grad_c(
            partition, plan.mode_axes, u_modes[c], val_tabs, deriv_tabs
        )
        vals[:, c], grads[:, :, c] = v_c, np.column_stack(g_c)
    u_sm = _recombine_stokeslet_from_laplace(
        pts, vals, grads, dim, int(f_3d.shape[2]),
        k0=float(np.real(plan.window.k_smooth_zero)), f_3d=f_3d,
    )
    sc, w = plan.subcell, plan.window
    if dim == 2:
        assert w.poly_coeffs_aux is not None
        pa = np.ascontiguousarray(w.poly_coeffs_aux, np.float64)
        pb = np.r_[pa[1:] * np.arange(1, len(pa), dtype=np.float64), 0.0]
    else:
        pa = np.ascontiguousarray(w.poly_coeffs, np.float64)
        pb = pa * (1.0 - np.arange(len(pa), dtype=np.float64))
    outs = _run_chunk_p2p(
        sc.micro_chunks, dim, np.ascontiguousarray(f_3d[sc.order_c], np.float64),
        u_init=np.ascontiguousarray(u_sm[sc.order_c], np.float64),
        poly_a=pa, poly_b=pb, r_cut=plan.r_cut, is_short=True,
    )
    out = np.ascontiguousarray(outs[sc.inv_order_c])
    return (out if is_mrhs else out[:, :, 0]), (time.perf_counter() - t0) * 1e3


def _apply_direct_dl_list1(
    partition: BoxPartition, dipole_sorted: np.ndarray, *,
    kernel_type: KernelKind, param: float, min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Evaluate off-ball double-layer List-1 direct P2P in 2D or 3D."""
    t0, dim = time.perf_counter(), partition.dim
    eps_r2 = max(1e-28, 0.0 if min_r is None else float(min_r) ** 2)
    is_cplx_k = kernel_type == "helmholtz"
    if dim == 3:
        kid = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]

        def _run_3d(d_r: np.ndarray) -> np.ndarray:
            o = _run_chunk_p2p(
                partition.direct_chunks, 3, d_r[:, :, None],
                eps_r2=eps_r2, dl_kid=kid, param=param,
            )
            ore = np.ascontiguousarray(o[:, 0, 0], np.float64)
            return ore + 1j * o[:, 1, 0] if is_cplx_k else ore

        return (
            np.ascontiguousarray(_ff._apply_cplx_real(dipole_sorted, _run_3d)),
            (time.perf_counter() - t0) * 1e3,
        )
    pts, offs = partition.pts_sorted, partition.box_offsets
    is_c = is_cplx_k or bool(np.iscomplexobj(dipole_sorted))
    out_2d = np.zeros(len(pts), dtype=np.complex128 if is_c else np.float64)
    for s_arr, t_arr in partition.offset_pairs.values():
        for sb, tb in zip(s_arr, t_arr, strict=True):
            s0, s1 = int(offs[sb]), int(offs[sb + 1])
            t0_i, t1_i = int(offs[tb]), int(offs[tb + 1])
            dx = pts[t0_i:t1_i, None, 0] - pts[None, s0:s1, 0]
            dy = pts[t0_i:t1_i, None, 1] - pts[None, s0:s1, 1]
            ds = dipole_sorted[s0:s1]
            km = _lb._eval_dl_kernel_2d(
                dx, dy, ds[None, :, 0], ds[None, :, 1],
                kernel_type=kernel_type, param=param,
            )
            out_2d[t0_i:t1_i] += np.sum(
                np.where(dx * dx + dy * dy > eps_r2, km, 0.0), axis=1
            )
    return out_2d, (time.perf_counter() - t0) * 1e3


def _apply_proxy_dl_list1(
    partition: BoxPartition, plan: ProxyWindowedList1Plan,
    dipole_sorted: np.ndarray, val_tabs: tuple[np.ndarray, ...],
    deriv_tabs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    """Evaluate double-layer List-1 via dipole proxy-windowed smooth + micro-core."""
    t0, dim, n_pts = time.perf_counter(), partition.dim, len(partition.pts_sorted)

    def _div(u_m: np.ndarray) -> np.ndarray:
        return -sum(
            (_ff._interp_cheb_grad_c(
                partition, plan.mode_axes, u_m[a], val_tabs, deriv_tabs
            )[1][a] for a in range(dim)),
            np.zeros(n_pts),
        )

    def _smooth(d_r: np.ndarray) -> np.ndarray:
        pr = _div(_anterp_smooth_orbits(partition, plan, d_r, val_tabs, "re"))
        if not plan.window.is_complex:
            return pr
        return pr + 1j * _div(
            _anterp_smooth_orbits(partition, plan, d_r, val_tabs, "im")
        )

    pot_sm = _ff._apply_cplx_real(dipole_sorted, _smooth)
    sc, r_cut = plan.subcell, plan.r_cut
    pts_c, d_c = np.column_stack(sc.pts_axes), dipole_sorted[sc.order_c]
    pairs = cKDTree(pts_c).query_pairs(r=r_cut, output_type="ndarray")
    if len(pairs) > 0:
        ia, ja = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
        diff = pts_c[ia] - pts_c[ja]
        r2 = np.sum(diff * diff, axis=1)
        ok = (r2 > 1e-28) & (r2 < r_cut * r_cut)
        iv, rv = ia[ok], np.sqrt(r2[ok])
        ndot = np.sum(diff[ok] * d_c[ja[ok]], axis=1)
        pv, w_p = np.polynomial.polynomial.polyval, plan.window
        if dim == 3:
            u, pc = rv / r_cut, w_p.poly_coeffs
            dpc = pc[1:] * np.arange(1, len(pc), dtype=np.float64)
            k_sh = ((pv(u, pc) - u * pv(u, dpc)) / (4.0 * math.pi * rv**3)) * ndot
        else:
            s, pl, pr = (rv / r_cut) ** 2, w_p.poly_coeffs, w_p.poly_coeffs_aux
            assert pr is not None
            dpl = pv(s, pl[1:] * np.arange(1, len(pl), dtype=np.float64))
            dpr = pv(s, pr[1:] * np.arange(1, len(pr), dtype=np.float64))
            dk = (-1.0 / (4.0 * math.pi)) * (pv(s, pl) / s + np.log(s) * dpl) + dpr
            k_sh = (-2.0 / (r_cut * r_cut)) * dk * ndot
        add_c = np.zeros(n_pts, dtype=pot_sm.dtype)
        np.add.at(add_c, iv, k_sh)
        pot_sm = pot_sm + add_c[sc.inv_order_c]
    return pot_sm, (time.perf_counter() - t0) * 1e3


@dataclass(frozen=True)
class LocalBallLayerConfig:
    """Configuration for :class:`LocalBallLayerSolver`."""

    tol: float = 1e-6
    kernel_type: LayerKernelKind = "laplace"
    potential_kind: PotentialKind = "single"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    list1_mode: LayerList1Mode = "auto"
    window_kind: WindowKind = "pswf0"
    level: int | None = None
    r_ball: float | None = None
    q_ord: int | None = None
    q_far: int | None = None
    target_leaf_density: int = 64
    sub_div: int = 2

    def __post_init__(self) -> None:
        if self.tol <= 0.0 or self.tol > 0.1:
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if self.kernel_type not in _m.VALID_LAYER_KERNELS:
            raise ValueError(
                f"Unsupported kernel_type={self.kernel_type!r}; "
                f"supported kernels are {sorted(_m.VALID_LAYER_KERNELS)} "
                "(4th-order biharmonic layer potentials require a separate "
                "pair of boundary-condition operators)"
            )
        if self.potential_kind not in _m.VALID_POTENTIAL_KINDS:
            raise ValueError(
                f"Unsupported potential_kind={self.potential_kind!r}; "
                f"expected one of {sorted(_m.VALID_POTENTIAL_KINDS)}"
            )
        if self.kernel_type == "stokeslet" and self.potential_kind == "double":
            raise ValueError(
                "potential_kind='double' (stresslet) is not supported for "
                "kernel_type='stokeslet'; use potential_kind='stokeslet' or 'single'"
            )
        if self.potential_kind == "stokeslet" and self.kernel_type != "stokeslet":
            raise ValueError(
                "potential_kind='stokeslet' requires kernel_type='stokeslet', "
                f"got kernel_type={self.kernel_type!r}"
            )
        if self.list1_mode not in _m.VALID_LAYER_LIST1_MODES:
            raise ValueError(f"Unsupported list1_mode={self.list1_mode!r}")
        if self.window_kind not in VALID_WINDOW_KINDS:
            raise ValueError(f"Unsupported window_kind={self.window_kind!r}")
        if self.kernel_type == "yukawa" and self.kappa <= 0.0:
            raise ValueError("kappa must be positive for kernel_type='yukawa'")
        if self.kernel_type == "helmholtz" and self.helmholtz_k <= 0.0:
            raise ValueError(
                "helmholtz_k must be positive for kernel_type='helmholtz'"
            )
        if self.r_ball is not None and self.r_ball <= 0.0:
            raise ValueError(f"r_ball must be positive, got {self.r_ball!r}")

    @property
    def kernel_param(self) -> float:
        """Return active PDE parameter (``kappa``, ``helmholtz_k``, or ``0.0``)."""
        if self.kernel_type == "yukawa":
            return float(self.kappa)
        return float(self.helmholtz_k) if self.kernel_type == "helmholtz" else 0.0


@dataclass(frozen=True)
class LocalBallLayerResult:
    """Result container returned by :class:`LocalBallLayerSolver`."""

    potential: np.ndarray
    list1_mode_used: Literal["cheb_direct", "proxy_windowed"]
    timing_ms: dict[str, float]
    metrics: dict[str, Any]


class LocalBallLayerSolver:
    """End-to-end 2D curve & 3D surface local-ball + unified List-1 + FMM solver."""

    def __init__(
        self, queue: cl.CommandQueue | None,
        mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
        config: LocalBallLayerConfig | None = None,
    ) -> None:
        t0 = time.perf_counter()
        self.queue, self.mesh = queue, mesh
        self.config = cfg = LocalBallLayerConfig() if config is None else config
        self.dim = dim = mesh.dim
        self.is_stokeslet = (
            cfg.kernel_type == "stokeslet" or cfg.potential_kind == "stokeslet"
        )
        tb = max(1.0, mesh.n_nodes / max(1, cfg.target_leaf_density))
        l_est = round(math.log(tb, 1 << (dim - 1)))
        self.level = (
            max(2, min(7 if dim == 2 else 5, l_est))
            if cfg.level is None else int(cfg.level)
        )
        _, _, self.partition = _ff._shifted_box_partition(mesh.nodes, self.level)
        sk: KernelKind = (
            "laplace" if self.is_stokeslet else cast(KernelKind, cfg.kernel_type)
        )
        param = 0.0 if self.is_stokeslet else cfg.kernel_param
        self._scalar_kernel: KernelKind = sk
        self._param = param
        sel = select_window_parameters(
            dim, cfg.tol, kernel_type=sk, param_h=abs(param) * self.partition.h,
            window_kind=cfg.window_kind,
        )
        g_pad = 2 if (self.is_stokeslet or cfg.potential_kind == "double") else 0
        self.q_far = sel.q_far + g_pad if cfg.q_far is None else int(cfg.q_far)
        raw_m = (
            select_list1_mode(
                dim, self.partition.avg_leaf_density, cfg.tol, kernel_type=sk
            )
            if cfg.list1_mode == "auto" else cfg.list1_mode
        )
        eq = sel.q_ord if cfg.q_ord is None else cfg.q_ord
        ok_p = raw_m == "proxy_windowed" and (
            cfg.list1_mode != "auto" or (eq + g_pad) ** dim <= MAX_PROXY_NODAL_POINTS
        )
        self.list1_mode_used: Literal["cheb_direct", "proxy_windowed"] = (
            "proxy_windowed" if ok_p else "cheb_direct"
        )
        def_r = (0.85 if dim == 2 else 0.45) * mesh.min_panel_h
        req_r = min(
            float(cfg.r_ball) if cfg.r_ball is not None else def_r,
            (0.95 if cfg.r_ball is not None else 0.9) * self.partition.h,
        )
        self.proxy_plan: ProxyWindowedList1Plan | None = None
        self._proxy_val_tabs: tuple[np.ndarray, ...] | None = None
        self._proxy_deriv_tabs: tuple[np.ndarray, ...] | None = None
        if ok_p:
            r_ratio = (
                float(cfg.r_ball) / self.partition.h
                if (cfg.r_ball is not None and cfg.r_ball <= self.partition.h)
                else None
            )
            q_max = round(MAX_PROXY_NODAL_POINTS ** (1.0 / dim))
            eff_q = (
                int(cfg.q_ord) if cfg.q_ord is not None
                else min(sel.q_ord + (g_pad if dim == 2 else min(g_pad, 1)), q_max)
            )
            self.proxy_plan = build_proxy_list1_plan(
                self.partition, tol=cfg.tol, kernel_type=sk, param=param,
                window_kind=cfg.window_kind, r_cut_ratio=r_ratio,
                q_ord=eff_q, sub_div=cfg.sub_div,
            )
            if self.is_stokeslet or cfg.potential_kind == "double":
                self._proxy_val_tabs, self._proxy_deriv_tabs = (
                    _ff._build_cheb_val_deriv_tables_c(
                        self.partition, self.proxy_plan.q_ord
                    )
                )
        p_kw: dict[str, Any] = {
            "kernel_type": cfg.kernel_type, "param": param,
            "potential_kind": cfg.potential_kind, "tol": cfg.tol,
            "mask_r": req_r if self.list1_mode_used == "cheb_direct" else 0.0,
        }
        self.local_plan_2d: _lb.LocalBallPlan2D | None = None
        self.local_plan_3d: _lb.LocalBallPlan3D | None = None
        if dim == 2:
            assert isinstance(mesh, _m.CurvePanelMesh2D)
            self.local_plan_2d = _lb.build_local_ball_plan_2d(mesh, **p_kw)
            pmr = self.local_plan_2d.mask_r
        else:
            assert isinstance(mesh, _m.SurfacePanelMesh3D)
            self.local_plan_3d = _lb.build_local_ball_plan_3d(mesh, **p_kw)
            pmr = self.local_plan_3d.mask_r
        self.r_ball = (
            self.proxy_plan.r_cut if (ok_p and self.proxy_plan) else (
                req_r if ok_p else pmr
            )
        )
        self._min_r = self.r_ball if self.r_ball > 0.0 else None
        self.far_bridge: _ff._SurfaceFarFieldBridgeBase | None = (
            None if self.level < 2 else (
                _ff._NativeCPUSurfaceFarFieldBridge(
                    self.partition, q_far=self.q_far, kernel_type=sk, param=param
                ) if queue is None else _ff.SparseSurfaceFarFieldBridge(
                    queue, self.partition, q_far=self.q_far, tol=cfg.tol,
                    kernel_type=sk, param=param,
                )
            )
        )
        self.setup_ms = (time.perf_counter() - t0) * 1e3

    def _apply_local_ball(self, dens: np.ndarray) -> tuple[np.ndarray, float]:
        """Evaluate Stage-1 local-ball singular quadrature for *dens*."""
        if self.dim == 2:
            assert self.local_plan_2d is not None
            return _lb.apply_local_ball_2d(self.local_plan_2d, dens)
        assert self.local_plan_3d is not None
        return _lb.apply_local_ball_3d(self.local_plan_3d, dens)

    def _proxy_tables(self) -> tuple[
        ProxyWindowedList1Plan, tuple[np.ndarray, ...], tuple[np.ndarray, ...]
    ]:
        """Return initialized proxy plan and Chebyshev value/deriv tables."""
        assert (
            self.proxy_plan is not None
            and self._proxy_val_tabs is not None
            and self._proxy_deriv_tabs is not None
        )
        return self.proxy_plan, self._proxy_val_tabs, self._proxy_deriv_tabs

    def _finalize(
        self, u_ball: np.ndarray, u_l1: np.ndarray, u_far: np.ndarray, *,
        ball_ms: float, list1_ms: float, far_ms: float, t_all: float,
        n_rhs: int, squeeze_2d: bool = False,
    ) -> LocalBallLayerResult:
        """Unpermute off-ball total, add Stage-1 ball, and wrap result."""
        off = (u_l1 + u_far)[self.partition.inv_order]
        pot_total = u_ball + (off[:, 0] if squeeze_2d else off)
        m: dict[str, Any] = {
            "dim": self.dim, "geometry": self.mesh.name,
            "kernel_type": self.config.kernel_type,
            "potential_kind": self.config.potential_kind,
            "n_nodes": self.mesh.n_nodes, "n_panels": self.mesh.n_panels,
            "n_rhs": int(n_rhs), "level": self.level,
            "n_boxes": self.partition.n_boxes,
            "avg_leaf_density": self.partition.avg_leaf_density,
            "h": self.partition.h, "r_ball": self.r_ball, "q_far": self.q_far,
        }
        if self.proxy_plan is not None:
            m.update(
                q_ord=self.proxy_plan.q_ord, r_cut=self.proxy_plan.r_cut,
                window_kind=self.proxy_plan.window.window_kind,
            )
        return LocalBallLayerResult(
            potential=np.ascontiguousarray(pot_total),
            list1_mode_used=self.list1_mode_used,
            timing_ms={
                "local_ball_ms": ball_ms, "list1_off_ball_ms": list1_ms,
                "far_field_fmm_ms": far_ms,
                "total_ms": (time.perf_counter() - t_all) * 1e3,
                "setup_ms": self.setup_ms,
            },
            metrics=m,
        )

    def evaluate(self, density: np.ndarray) -> LocalBallLayerResult:
        """Evaluate the on-surface layer potential for *density*."""
        t_all, dens, part = time.perf_counter(), np.asarray(density), self.partition
        if self.is_stokeslet:
            return self._evaluate_stokeslet(dens, t_all)
        if self.config.potential_kind == "double":
            return self._evaluate_double_layer(dens, t_all)

        is_mrhs = dens.ndim == 2
        qw = self.mesh.quad_weights[:, None] if is_mrhs else self.mesh.quad_weights
        w_s = np.ascontiguousarray((dens * qw)[part.order])
        pot_ball, ball_ms = self._apply_local_ball(dens)
        if self.list1_mode_used == "proxy_windowed":
            assert self.proxy_plan is not None
            pot_l1, l1_st = apply_proxy_list1(
                part, self.proxy_plan, w_s, backend="loopty-c",
                queue=self.queue, exclude_self=True,
            )
            l1_ms = l1_st["total_list1_ms"]
        elif (
            self.dim == 2 and self._scalar_kernel == "laplace"
            and is_mrhs and native_c_available()
        ):
            t1 = time.perf_counter()
            er2 = max(1e-28, 0.0 if self._min_r is None else self._min_r**2)
            pot_l1 = _ff._apply_cplx_real(
                w_s, lambda wr: _run_chunk_p2p(
                    part.direct_chunks, 2, wr[:, None], eps_r2=er2, is_laplace=True
                )[:, 0, :],
            )
            l1_ms = (time.perf_counter() - t1) * 1e3
        else:
            pot_l1, l1_ms = apply_direct_list1(
                part, w_s, kernel_type=self._scalar_kernel, param=self._param,
                backend="loopty-c", queue=self.queue, exclude_self=True,
                tol=self.config.tol, min_r=self._min_r,
            )
        pot_far, far_ms = (
            self.far_bridge.evaluate_values(part, w_s)
            if self.far_bridge is not None else (np.zeros_like(pot_l1), 0.0)
        )
        return self._finalize(
            pot_ball, pot_l1, pot_far, ball_ms=ball_ms, list1_ms=l1_ms,
            far_ms=far_ms, t_all=t_all, n_rhs=int(dens.shape[1]) if is_mrhs else 1,
        )

    def _evaluate_double_layer(
        self, dens: np.ndarray, t_all: float
    ) -> LocalBallLayerResult:
        """Evaluate 2D/3D scalar double-layer principal-value potential."""
        if dens.ndim not in (1, 2):
            raise ValueError(
                f"Double-layer evaluation expects 1D or 2D density, "
                f"got shape {dens.shape}"
            )
        is_mrhs, part = dens.ndim == 2, self.partition
        d2 = dens if is_mrhs else dens[:, None]
        n_rhs = int(d2.shape[1])
        pot_ball, ball_ms = self._apply_local_ball(dens)
        dip_cols = [
            np.ascontiguousarray(((d2[:, r] * self.mesh.quad_weights)[:, None]
                                  * self.mesh.normals)[part.order])
            for r in range(n_rhs)
        ]
        l1_res = [
            _apply_proxy_dl_list1(part, *self._proxy_tables()[:1], dip,
                                  *self._proxy_tables()[1:])
            if self.list1_mode_used == "proxy_windowed"
            else _apply_direct_dl_list1(
                part, dip, kernel_type=self._scalar_kernel,
                param=self._param, min_r=self._min_r,
            )
            for dip in dip_cols
        ]
        pot_l1, l1_ms = (
            np.column_stack([x[0] for x in l1_res]), sum(x[1] for x in l1_res)
        )
        if self.far_bridge is not None:
            _, gf, far_ms = self.far_bridge.evaluate_values_and_grads(
                part, np.ascontiguousarray(np.concatenate(dip_cols, axis=1))
            )
            pot_far = np.column_stack([
                -sum(gf[:, a, r * self.dim + a] for a in range(self.dim))
                for r in range(n_rhs)
            ])
        else:
            pot_far, far_ms = np.zeros_like(pot_l1), 0.0
        return self._finalize(
            pot_ball, pot_l1, pot_far, ball_ms=ball_ms, list1_ms=l1_ms,
            far_ms=far_ms, t_all=t_all, n_rhs=n_rhs, squeeze_2d=not is_mrhs,
        )

    def _evaluate_stokeslet(
        self, forces: np.ndarray, t_all: float
    ) -> LocalBallLayerResult:
        """Evaluate 2D/3D Stokeslet velocity for ``(N, dim)`` or ``(N, dim, K)``."""
        dim, part, is_mrhs = self.dim, self.partition, forces.ndim == 3
        if forces.ndim not in (2, 3) or forces.shape[1] != dim:
            raise ValueError(
                f"Stokeslet evaluation expects forces shape (N, {dim}) or "
                f"(N, {dim}, K), got {forces.shape}"
            )
        n_rhs, qw = (int(forces.shape[2]) if is_mrhs else 1), self.mesh.quad_weights
        w = qw[:, None, None] if is_mrhs else qw[:, None]
        f_s = np.ascontiguousarray((forces * w)[part.order], np.float64)
        u_ball, ball_ms = self._apply_local_ball(forces)
        if self.list1_mode_used == "proxy_windowed":
            plan, vt, dt = self._proxy_tables()
            u_l1, l1_ms = _apply_proxy_stokeslet_list1(part, plan, f_s, vt, dt)
        else:
            t1 = time.perf_counter()
            er2 = max(1e-28, 0.0 if self._min_r is None else self._min_r**2)
            u_3d = _run_chunk_p2p(
                part.direct_chunks, dim, f_s if is_mrhs else f_s[:, :, None],
                eps_r2=er2,
            )
            u_l1, l1_ms = (
                (u_3d if is_mrhs else u_3d[:, :, 0]),
                (time.perf_counter() - t1) * 1e3,
            )
        if self.far_bridge is not None:
            f_3d = f_s if is_mrhs else f_s[:, :, None]
            vals, grads, far_ms = self.far_bridge.evaluate_values_and_grads(
                part, _pack_stokeslet_laplace_channels(part.pts_sorted, f_3d)
            )
            u_f3 = _recombine_stokeslet_from_laplace(
                part.pts_sorted, vals, grads, dim, n_rhs
            )
            u_far = u_f3 if is_mrhs else u_f3[:, :, 0]
        else:
            u_far, far_ms = np.zeros_like(u_l1), 0.0
        return self._finalize(
            u_ball, u_l1, u_far, ball_ms=ball_ms, list1_ms=l1_ms,
            far_ms=far_ms, t_all=t_all, n_rhs=n_rhs,
        )
