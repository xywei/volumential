# SPDX-License-Identifier: MIT
"""Dimension-independent :math:`B_d` proxy-volume and direct List-1 evaluators."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from loopty import Rows
from loopty.ir.dim_generic import stencil_offsets
from numpy.polynomial.chebyshev import cheb2poly, chebfit, chebpts1
from numpy.polynomial.polynomial import polyval
from scipy import special
from scipy.spatial.distance import cdist

from volumential._runtime.device import to_host
from volumential.fmm.unified_boxcode import windows as _w
from volumential.fmm.unified_boxcode.kernels import (
    _compile_and_launch as _k,
    _kernels as _kk,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    WindowKind,
    WindowSplitSpec,
)


if TYPE_CHECKING:
    import pyopencl as cl

List1Mode = Literal["auto", "proxy_windowed", "direct_p2p"]
VALID_LIST1_MODES: frozenset[str] = frozenset(
    {"auto", "proxy_windowed", "direct_p2p"}
)
MAX_PROXY_NODAL_POINTS: int = 4096
_POLY3D_DEGS: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 16, 18)
_f64 = lambda a: np.ascontiguousarray(a, np.float64)  # noqa: E731
_i32 = lambda a: np.ascontiguousarray(a, np.int32)  # noqa: E731
@dataclass(frozen=True)
class ChunkedPointGrid:
    """Zero-gather contiguous ``(n_chunks, blk)`` SoA layout for SIMD P2P."""
    dim: int
    blk: int
    n_chunks: int
    chunk_axes: tuple[np.ndarray, ...]
    chunk_nbrs: Rows
    pt_to_slot: np.ndarray
    n_pairs_padded: int
@dataclass(frozen=True)
class BoxPartition:
    """Unstructured point cloud sorted into uniform :math:`d`-D leaf boxes."""
    dim: int
    level: int
    n_side: int
    h: float
    domain_lo: np.ndarray
    domain_width: float
    order: np.ndarray
    inv_order: np.ndarray
    pts_sorted: np.ndarray
    pts_axes: tuple[np.ndarray, ...]
    box_offsets: np.ndarray
    pt_box: np.ndarray
    box_pids: Rows
    box_centers: np.ndarray
    box_ijk: np.ndarray
    direct_chunks: ChunkedPointGrid
    offset_pairs: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]]
    n_boxes: int
    avg_leaf_density: float
@dataclass(frozen=True)
class SubCellGrid:
    """Sub-bucketed spatial cell grid for localized short-range P2P."""
    dim: int
    n_cells: int
    stencil_len: int
    order_c: np.ndarray
    inv_order_c: np.ndarray
    cell_offsets: np.ndarray
    pts_axes: tuple[np.ndarray, ...]
    micro_chunks: ChunkedPointGrid
@dataclass(frozen=True)
class ProxyWindowedList1Plan:
    """Precomputed :math:`B_d` orbit-SVD smooth tables and micro-core grid."""
    dim: int
    tol: float
    r_cut: float
    q_ord: int
    window: WindowSplitSpec
    modes: np.ndarray
    mode_axes: tuple[np.ndarray, ...]
    canon_ops: dict[tuple[int, ...], dict[str, Any]]
    canon_groups: dict[tuple[int, ...], list[dict[str, Any]]]
    subcell: SubCellGrid
    setup_ms: float
def _grid_strides(n_side: int, dim: int) -> np.ndarray:
    return np.array([n_side ** (dim - 1 - a) for a in range(dim)], np.int64)
def _apply_complex_linear(
    arr: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    out = fn(_f64(np.real(arr)))
    return out + 1j * fn(_f64(np.imag(arr))) if np.iscomplexobj(arr) else out
def _shifted_box_partition(
    pts: np.ndarray, level: int
) -> tuple[np.ndarray, float, BoxPartition]:
    lo, hi = pts.min(0), pts.max(0)
    w = max(float(np.max(hi - lo)) * 1.04, 1e-6)
    ps = np.ascontiguousarray(pts - (0.5 * (lo + hi) - 0.5 * w)[None])
    return ps, w, build_box_partition(
        ps, level=level, domain_lo=np.zeros(pts.shape[1]), domain_width=w
    )
def _box_chunk_starts(offs: np.ndarray, blk: int) -> tuple[np.ndarray, np.ndarray]:
    cnt = np.diff(offs)
    ncb = np.where(cnt > 0, (cnt + blk - 1) // blk, 0).astype(np.int32)
    return ncb, np.r_[np.int32(0), np.cumsum(ncb, dtype=np.int32)]
def _eps_r2(scale: float, dt_s: str, min_r: float | None = None) -> float:
    b = (max(1e-36, min(1e-28, (1e-6 * scale) ** 2)) if dt_s == "float32"
         else max(1e-300, min(1e-28, (1e-12 * scale) ** 2)))
    return b if min_r is None else max(b, float(min_r) ** 2)
def _check_ocl(backend: str, queue: cl.CommandQueue | None, fn: str) -> None:
    if backend == "opencl":
        _kk._require_pyopencl()
        if queue is None:
            raise ValueError(f"{fn}(backend='opencl') requires an OpenCL queue.")
def build_ball_modes(dim: int, q_ord: int) -> np.ndarray:
    """Build :math:`B_d`-invariant Euclidean-ball Chebyshev mode indices."""
    if dim not in (1, 2, 3) or q_ord < 1:
        raise ValueError(f"Invalid (dim, q_ord)={(dim, q_ord)!r}")
    idx = np.stack([g.ravel() for g in np.meshgrid(
        *([np.arange(q_ord)] * dim), indexing="ij"
    )], -1)
    m = idx[np.sum(idx * idx, -1) <= (q_ord - 1) ** 2 + 1e-12]
    par = np.zeros(len(m), np.int64)
    for a in range(dim):
        par = (par << 1) | (m[:, a] & 1)
    return _i32(m[np.argsort(par, kind="stable")])
def _project_nodal_to_modes(
    t_nodal: np.ndarray, dim: int, q: int, modes: np.ndarray
) -> np.ndarray:
    m1 = (2.0 / q) * np.cos(np.outer(np.arange(q), np.arccos(chebpts1(q))))
    m1[0] *= 0.5
    arr = t_nodal.reshape((q,) * (2 * dim))
    for a in range(2 * dim):
        arr = np.moveaxis(np.tensordot(m1, arr, ([1], [a])), 0, a)
    fidx = modes.astype(np.int64) @ _grid_strides(q, dim)
    return np.ascontiguousarray(arr.reshape(q**dim, q**dim)[np.ix_(fidx, fidx)])
def canonical_bd_offset(
    off: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Canonicalize a List-1 offset in ``{-1, 0, 1}^d`` under :math:`B_d`."""
    perm = tuple(sorted(range(len(off)), key=lambda a: -abs(off[a])))
    return (tuple(abs(off[a]) for a in perm), perm,
            tuple(1 if off[a] >= 0 else -1 for a in perm))
def _mode_perm_and_signs(
    modes: np.ndarray, perm: tuple[int, ...], signs: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dim, nm = modes.shape[1], len(modes)
    lk = {tuple(map(int, m)): i for i, m in enumerate(modes)}
    fp, fs = np.empty(nm, np.int32), np.empty(nm)
    for mc, k in enumerate(modes):
        orig, s = [0] * dim, 1.0
        for a in range(dim):
            orig[perm[a]] = int(k[a])
            s = -s if (signs[a] < 0 and (int(k[a]) & 1)) else s
        fp[mc], fs[mc] = lk[tuple(orig)], s
    ip, isg = np.empty(nm, np.int32), np.empty(nm)
    ip[fp], isg[fp] = np.arange(nm, dtype=np.int32), fs
    return fp, fs, ip, isg
def _build_chunked_point_grid(
    pts_s: np.ndarray, offs: np.ndarray, nbrs: list[list[int]], *,
    r_cut: float | None = None, blk: int | None = None,
) -> ChunkedPointGrid:
    n_pts, dim, nb = *pts_s.shape, len(offs) - 1
    blk = (32 if (n_pts / max(1, nb)) >= 16.0 else 16) if blk is None else blk
    ncb, bcs = _box_chunk_starts(offs, blk)
    nc = int(bcs[-1])
    c_axes = tuple(np.empty((nc, blk)) for _ in range(dim))
    p2s, c_lo, c_hi = (np.empty(n_pts, np.int32), np.empty((nc, dim)),
                       np.empty((nc, dim)))
    for b in range(nb):
        p0, p1, c0 = int(offs[b]), int(offs[b + 1]), int(bcs[b])
        for ci in range(int(ncb[b])):
            cid, s0 = c0 + ci, p0 + ci * blk
            sub = pts_s[s0 : min(p1, s0 + blk)]
            ln = len(sub)
            for a in range(dim):
                c_axes[a][cid, :ln] = sub[:, a]
                if ln < blk:
                    c_axes[a][cid, ln:] = sub[0, a]
            p2s[s0 : s0 + ln] = cid * blk + np.arange(ln, dtype=np.int32)
            c_lo[cid], c_hi[cid] = sub.min(0), sub.max(0)
    cc_l, cc_n, rc2 = ([], np.empty(nc, np.int32),
                       None if r_cut is None else r_cut * r_cut)
    for b in range(nb):
        if (c1 := int(bcs[b + 1])) > (c0 := int(bcs[b])):
            cl = [np.arange(int(bcs[j]), int(bcs[j + 1]), dtype=np.int32)
                  for j in nbrs[b] if bcs[j + 1] > bcs[j]]
            cand = np.concatenate(cl) if cl else np.empty(0, np.int32)
            for tc in range(c0, c1):
                keep = cand
                if rc2 is not None and len(cand):
                    db = np.maximum(0.0, np.maximum(
                        c_lo[tc][None] - c_hi[cand], c_lo[cand] - c_hi[tc][None]
                    ))
                    keep = cand[np.sum(db * db, 1) < rc2]
                cc_l.append(keep)
                cc_n[tc] = len(keep)
    co = np.r_[np.int32(0), np.cumsum(cc_n, dtype=np.int32)]
    cf = _i32(np.concatenate(cc_l)) if cc_l else np.empty(0, np.int32)
    return ChunkedPointGrid(
        dim, blk, nc, c_axes, Rows(cf, offsets=co), p2s, int(co[-1]) * blk * blk
    )
def _bin_points_uniform(
    pts: np.ndarray, lo: np.ndarray, cw: float, n_side: int,
    stencil: list[tuple[int, ...]], *, rec_pairs: bool = False,
) -> tuple[Any, ...]:
    n_pts, dim = pts.shape
    st = _grid_strides(n_side, dim)
    flat = np.clip(np.floor((pts - lo[None]) / cw).astype(np.int64),
                   0, n_side - 1) @ st
    order = np.argsort(flat, kind="stable")
    inv_o = np.empty_like(order)
    inv_o[order] = np.arange(n_pts)
    pts_s = _f64(pts[order])
    uf, fidx = np.unique(flat[order], return_index=True)
    nc, offs = len(uf), np.r_[fidx, n_pts].astype(np.int32)
    cijk = np.column_stack(np.unravel_index(uf, (n_side,) * dim)).astype(np.int64)
    lk, nbrs = {int(f): i for i, f in enumerate(uf)}, [[] for _ in range(nc)]
    opairs: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
    for off in stencil:
        sc = cijk + np.array(off, np.int64)[None]
        tc = np.where(np.all((sc >= 0) & (sc < n_side), 1))[0]
        sm, tm = [], []
        for tb, sf in zip(tc, (sc[tc] @ st) if len(tc) else (), strict=False):
            if (sb := lk.get(int(sf), -1)) >= 0:
                nbrs[int(tb)].append(sb)
                if rec_pairs:
                    sm.append(sb)
                    tm.append(int(tb))
        if rec_pairs:
            opairs[off] = (np.asarray(sm, np.int32), np.asarray(tm, np.int32))
    return order, inv_o, pts_s, offs, cijk, nbrs, opairs
def build_box_partition(
    points: np.ndarray, *, level: int, domain_lo: np.ndarray | None = None,
    domain_width: float | None = None,
) -> BoxPartition:
    """Partition an unstructured ``(n_pts, dim)`` cloud into uniform leaf boxes."""
    pts = np.asarray(points, float)
    pts = pts[:, None] if pts.ndim == 1 else pts
    if pts.ndim != 2 or pts.shape[1] not in (1, 2, 3) or level < 0:
        raise ValueError(f"Invalid points/level: {(pts.shape, level)!r}")
    n_pts, dim = pts.shape
    if domain_lo is None or domain_width is None:
        lo_r, hi_r = pts.min(0), pts.max(0)
        w = max(float(np.max(hi_r - lo_r)) * 1.02, 1e-6)
        lo = 0.5 * (lo_r + hi_r) - 0.5 * w
    else:
        lo, w = np.asarray(domain_lo, float).reshape(dim), float(domain_width)
    ns, h = 1 << int(level), w / (1 << int(level))
    order, inv_o, pts_s, bo, bijk64, nbrs, opairs = _bin_points_uniform(
        pts, lo, h, ns, list(stencil_offsets(dim, radius=1, kind="box")),
        rec_pairs=True,
    )
    bijk, nb = bijk64.astype(np.int32), len(bijk64)
    return BoxPartition(
        dim, int(level), ns, float(h), lo, float(w), order, inv_o, pts_s,
        tuple(_f64(pts_s[:, a]) for a in range(dim)), bo,
        _i32(np.repeat(np.arange(nb, dtype=np.int32), np.diff(bo))),
        Rows(np.arange(n_pts, dtype=np.int32), offsets=bo),
        _f64(lo[None] + (bijk + 0.5) * h), bijk,
        _build_chunked_point_grid(pts_s, bo, nbrs), opairs, nb,
        float(n_pts / max(1, nb)),
    )
def _build_subcell_grid(
    part: BoxPartition, r_cut: float, sub_div: int = 2
) -> SubCellGrid:
    dim, cw = part.dim, r_cut / sub_div
    nc, lim = max(1, math.ceil(part.domain_width / cw)), r_cut * r_cut * (1 + 1e-12)
    st = [o for o in product(range(-sub_div, sub_div + 1), repeat=dim)
          if sum((max(0, abs(v) - 1) * cw) ** 2 for v in o) < lim]
    oc, ioc, pc, offs, cijk, nbrs, _ = _bin_points_uniform(
        part.pts_sorted, part.domain_lo, cw, nc, st
    )
    return SubCellGrid(
        dim, len(cijk), len(st), oc, ioc, offs,
        tuple(_f64(pc[:, a]) for a in range(dim)),
        _build_chunked_point_grid(pc, offs, nbrs, r_cut=r_cut),
    )
def _fit_centered_mono(z: np.ndarray, vals: np.ndarray, deg: int) -> np.ndarray:
    cm = cheb2poly(chebfit(z, vals, deg))
    return _f64(np.pad(cm, (0, max(0, deg + 1 - len(cm))))[: deg + 1])
@lru_cache(maxsize=64)
def _fit_2d_bessel_poly(
    ktype: Literal["yukawa", "helmholtz"], param: float, r_max: float, deg: int
) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(chebpts1(max(48, 3 * deg + 8)), float)
    s, is_y = 0.5 * (z + 1.0), ktype == "yukawa"
    pr = param * r_max * np.sqrt(s)
    fl = special.i0(pr) if is_y else special.j0(pr)
    base = (0.5 / math.pi) * special.k0(pr) if is_y else -0.25 * special.y0(pr)
    return (_w._cheb_on_unit_to_monomial(chebfit(z, fl, deg), deg),
            _w._cheb_on_unit_to_monomial(
                chebfit(z, base + (0.25 / math.pi) * np.log(s) * fl, deg), deg
            ))
@lru_cache(maxsize=128)
def _fit_3d_yukawa_poly(
    param: float, r_max: float, target_err: float
) -> tuple[np.ndarray, int, float]:
    um, zt = abs(float(param)) * float(r_max), np.linspace(-1.0, 1.0, 129)
    nsq = 0 if um <= 4.0 else max(1, math.ceil(math.log2(um / 4.0)))
    ref, best = np.exp(-0.5 * um * (zt + 1.0)), None
    for sq in (nsq, nsq + 1):
        vm = um / float(1 << sq)
        for deg in _POLY3D_DEGS:
            zs = np.asarray(chebpts1(max(64, 4 * deg + 8)), float)
            poly = _fit_centered_mono(zs, np.exp(-0.5 * vm * (zs + 1.0)), deg)
            y = polyval(zt, poly)
            for _ in range(sq):
                y = y * y
            err = float(np.max(np.abs(y - ref) / np.maximum(ref, 1e-300)))
            best = (poly, sq, err) if (best is None or err < best[2]) else best
            if err <= target_err:
                return poly, sq, err
    assert best is not None
    return best
@lru_cache(maxsize=128)
def _fit_3d_helmholtz_poly(
    param: float, r_max: float, target_err: float
) -> tuple[np.ndarray, np.ndarray, int, float]:
    kv, um = abs(float(param)), abs(float(param)) * float(r_max)
    rr, zt = (1 if um > 9.0 else 0), np.linspace(-1.0, 1.0, 129)
    su = math.pi if rr else um
    ut = su * np.sqrt(np.maximum(0.5 * (zt + 1.0), 0.0))
    rc, rs, best = np.cos(ut), np.sin(ut), None
    sm = ut if rr else ut / max(kv, 1e-300)
    for deg in ((4, 6, 8, 10, 12) if rr else _POLY3D_DEGS):
        zs = np.asarray(chebpts1(max(64, 4 * deg + 8)), float)
        us = su * np.sqrt(np.maximum(0.5 * (zs + 1.0), 0.0))
        pc = _fit_centered_mono(zs, np.cos(us), deg)
        ps = _fit_centered_mono(zs, (1.0 if rr else kv) * np.sinc(us / math.pi), deg)
        err = max(float(np.max(np.abs(polyval(zt, pc) - rc))),
                  float(np.max(np.abs(sm * polyval(zt, ps) - rs))))
        best = (pc, ps, rr, err) if (best is None or err < best[3]) else best
        if err <= target_err:
            return pc, ps, rr, err
    assert best is not None
    return best
def select_list1_mode(
    dim: int, avg_leaf_density: float, tol: float, *,
    kernel_type: KernelKind = "laplace", n_rhs: int = 1,
) -> Literal["proxy_windowed", "direct_p2p"]:
    """Select ``"proxy_windowed"`` vs ``"direct_p2p"`` from SOTA-SIMD crossovers."""
    d = max(2.0, -math.log10(max(tol, 1e-14)))
    t, tr = (0 if d <= 3.5 else (1 if d <= 6.5 else 2)), (
        kernel_type in ("yukawa", "helmholtz")
    )
    if dim == 3:
        s = (((384.0 if kernel_type == "yukawa" else 512.0, 1024.0, 1792.0)[t]
              * (2.5 if n_rhs > 1 else 1.0)) if tr else (512.0, 1024.0, 2048.0)[t])
    elif dim == 2:
        s = ((48.0, 96.0, 112.0)[t] * (2.0 if n_rhs > 1 else 1.0) if tr
             else (128.0 if n_rhs >= 4 else (320.0, 400.0, 512.0)[t]))
    else:
        s = 32.0 if tr else 64.0
    return "proxy_windowed" if avg_leaf_density >= s else "direct_p2p"
def _run_chunked_p2p(
    cg: ChunkedPointGrid, pts3: np.ndarray, poly2: np.ndarray | None,
    params: np.ndarray, w_real: np.ndarray, *, pot_init: np.ndarray | None,
    has_im: bool, backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None, transform: str, dt: np.dtype[Any],
    c_kernel: Callable[..., Any], ocl_sched_fn: Callable[..., Any],
) -> tuple[np.ndarray, np.ndarray | None]:
    blk, is_m, no = cg.blk, w_real.ndim == 2, (2 if has_im else 1)
    w2 = w_real if is_m else w_real[:, None]
    p2 = None if pot_init is None else (pot_init if is_m else pot_init[:, None])
    nr, ci, li = w2.shape[1], cg.pt_to_slot // blk, cg.pt_to_slot % blk
    if backend == "loopty-c":
        cw = np.zeros((cg.n_chunks, nr, blk), dt)
        cw[ci, :, li] = w2.astype(dt, copy=False)
        pot = (np.zeros if p2 is not None else np.empty)(
            (no, cg.n_chunks, nr, blk), dt
        )
        if p2 is not None:
            pot[0, ci, :, li] = p2.astype(dt, copy=False)
        if poly2 is not None:
            c_kernel(pts3, cw, cg.chunk_nbrs, params, pot, poly2)
        else:
            c_kernel(pts3, cw, cg.chunk_nbrs, params, pot)
        ore, oim = _f64(pot[0, ci, :, li]), (_f64(pot[1, ci, :, li])
                                             if has_im else None)
        return (ore if is_m else ore[:, 0],
                (oim if is_m else oim[:, 0]) if oim is not None else None)
    assert queue is not None
    _, cla = _kk._require_pyopencl()
    cl_ = lambda a: _k.to_cl(queue, a)  # noqa: E731
    pts_d, par_d = cl_(pts3), cl_(params)
    poly_arg = {"poly": cl_(poly2)} if poly2 is not None else {}
    cnbr_d = Rows(cl_(np.asarray(cg.chunk_nbrs.values)),
                  offsets=cl_(np.asarray(cg.chunk_nbrs.offsets)))
    re_c, im_c = [], []
    for r in range(nr):
        cwf = np.zeros(cg.n_chunks * blk, dt)
        cwf[cg.pt_to_slot] = w2[:, r].astype(dt, copy=False)
        if p2 is not None:
            ph = np.zeros((no, cg.n_chunks * blk), dt)
            ph[0, cg.pt_to_slot] = p2[:, r].astype(dt, copy=False)
            pot_d = cl_(ph.reshape(no, cg.n_chunks, blk))
        else:
            pot_d = cla.empty(queue, (no, cg.n_chunks, blk), dtype=dt)
        _k.launch_opencl_2d(
            ocl_sched_fn, queue, transform, blk, cg.n_chunks, dt,
            {"pts": pts_d, "cw": cl_(cwf.reshape(cg.n_chunks, blk)),
             "cnbrs": cnbr_d, "params": par_d, "pot": pot_d, **poly_arg},
        ).wait()
        ph_o = np.asarray(to_host(queue, pot_d), float)
        re_c.append(ph_o[0].ravel()[cg.pt_to_slot])
        if has_im:
            im_c.append(ph_o[1].ravel()[cg.pt_to_slot])
    return (np.ascontiguousarray(np.column_stack(re_c) if is_m else re_c[0]),
            np.ascontiguousarray(np.column_stack(im_c) if is_m else im_c[0])
            if has_im else None)
def apply_direct_list1(
    partition: BoxPartition, weights_sorted: np.ndarray, *,
    kernel_type: KernelKind = "laplace", param: float = 0.0,
    backend: Literal["loopty-c", "opencl"] = "loopty-c",
    queue: cl.CommandQueue | None = None, transform: str = "auto",
    precision: Literal["fp64", "fp32"] = "fp64", exclude_self: bool = True,
    tol: float | None = None, use_cheb_poly: bool = True,
    min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Evaluate exact direct :math:`3^d`-box List-1 P2P via zero-gather SIMD."""
    _check_ocl(backend, queue, "apply_direct_list1")
    t0, dim = time.perf_counter(), partition.dim
    if (min_r is not None and min_r < 0.0) or (not exclude_self and dim != 1):
        raise ValueError(f"Invalid min_r={min_r!r}/exclude_self={exclude_self!r}")
    cg, kid = partition.direct_chunks, {"laplace": 0, "yukawa": 1, "helmholtz": 2}[
        kernel_type
    ]
    rm2d, use_2d = 2.0 * math.sqrt(2.0) * partition.h * 1.001, dim == 2 and kid in (
        1, 2
    )
    pa: np.ndarray | None = None
    pb: np.ndarray | None = None
    if use_2d:
        if (zm := abs(param) * rm2d) > 9.0:
            pts, offs = partition.pts_sorted, partition.box_offsets
            is_c = np.iscomplexobj(weights_sorted) or kid == 2
            pot = np.zeros(weights_sorted.shape, np.complex128 if is_c else float)
            rm = max(1e-14, 0.0 if min_r is None else float(min_r))
            for sa, ta in partition.offset_pairs.values():
                for sb, tb in zip(sa, ta, strict=True):
                    s0, s1 = int(offs[sb]), int(offs[sb + 1])
                    t0i, t1i = int(offs[tb]), int(offs[tb + 1])
                    d = np.linalg.norm(
                        pts[t0i:t1i, None] - pts[None, s0:s1], axis=-1
                    )
                    nz = d > rm
                    pot[t0i:t1i] += np.where(nz, _w.eval_free_space_kernel(
                        np.where(nz, d, 1.0), dim=2, kernel_type=kernel_type,
                        param=param,
                    ), 0.0) @ weights_sorted[s0:s1]
            return pot, (time.perf_counter() - t0) * 1e3
        pa, pb = _fit_2d_bessel_poly(
            "yukawa" if kid == 1 else "helmholtz", float(param), rm2d,
            16 if zm <= 3.5 else 24,
        )
    dt_s = ("float32" if (precision == "fp32" and backend == "loopty-c"
                          and not use_2d) else "float64")
    dt, rm3d = np.dtype(dt_s), 2.0 * math.sqrt(3.0) * partition.h * 1.001
    rm2_3d, um3d, nsq, hrr, up3d = rm3d * rm3d, float(param) * rm3d, 0, 0, 0
    if dim == 3 and use_cheb_poly and (
        (kid == 1 and 0.0 < um3d <= 500.0)
        or (kid == 2 and 0.0 < um3d <= (200.0 if dt_s == "float32" else 1e5))
    ):
        fl = 1e-5 if dt_s == "float32" else 1e-13
        pt = max(min(0.05 * float(tol), 1e-4) if tol is not None else fl, fl)
        if kid == 1:
            p0, nsq, err = _fit_3d_yukawa_poly(float(param), rm3d, pt)
            if err <= pt:
                pa, pb, up3d = p0, p0, 1
        else:
            pc, ps, hrr, err = _fit_3d_helmholtz_poly(float(param), rm3d, pt)
            if err <= pt:
                pa, pb, up3d = pc, ps, 1
    c1 = (math.ldexp(round(math.ldexp(2.0 * math.pi, 9)), -9)
          if dt_s == "float32" else 6.2831854820251465)
    c2 = (2.0 * math.pi - c1) if dt_s == "float32" else -1.748455600074497e-07
    p1 = ((1.0 / (2.0 * param) if abs(param) > 1e-15 else 0.0) if dim == 1
          else 1.0 / (rm2d * rm2d))
    p3 = (0.25 if dim == 2 else (2.0 / rm3d if kid == 1 else (
        2.0 / (math.pi * math.pi) if hrr else 2.0 / rm2_3d
    )))
    params = np.array([
        param, p1, rm2_3d, p3, 1.0 / (2.0 * math.pi), c1, c2,
        (-0.5, -1.0 / (4.0 * math.pi), 1.0 / (4.0 * math.pi))[dim - 1],
        _eps_r2(partition.h, dt_s, min_r), 1.0, 0.0,
    ], dtype=dt)
    pts3 = _k._pad3_stack(cg.chunk_axes, dt)
    poly2 = (
        np.ascontiguousarray(np.stack([pa, pb]), dt)
        if (pa is not None and pb is not None) else None
    )
    deg = int(poly2.shape[1]) if poly2 is not None else 1
    c_fn = (_k.compile_direct_p2p_c(
        dim, kid, cg.blk, dt_s, deg_p1=deg, n_sq=nsq, use_range_reduce=hrr,
        use_poly=up3d,
    ) if backend == "loopty-c" else (lambda *_: None))
    def _run_r(wr: np.ndarray) -> np.ndarray:
        ore, oim = _run_chunked_p2p(
            cg, pts3, poly2, params, wr, pot_init=None, has_im=(kid == 2),
            backend=backend, queue=queue, transform=transform, dt=dt, c_kernel=c_fn,
            ocl_sched_fn=lambda tk, wg=32, owg=1: _k.unified_direct_p2p_schedule(
                dim, kid, tk, wg, owg, deg_p1=deg, n_sq=nsq, use_range_reduce=hrr,
                use_poly=bool(up3d),
            ),
        )
        return (ore + 1j * oim) if oim is not None else ore
    out = _apply_complex_linear(weights_sorted, _run_r)
    if not exclude_self and dim == 1:
        out = out + ((1.0 if kid == 1 else (1j if kid == 2 else 0.0))
                     / (2.0 * param) if kid else 0.0) * weights_sorted
    return out, (time.perf_counter() - t0) * 1e3
def _pack_orbit_block(
    t_mat: np.ndarray, par_slices: list[tuple[int, int]],
    is_self: bool, svd_tol: float,
) -> dict[str, Any]:
    nm = t_mat.shape[0]
    if is_self:
        blks = []
        for s0, s1 in par_slices:
            bsz, npad = s1 - s0, ((s1 - s0 + 15) // 16) * 16
            bp = np.zeros((bsz, npad))
            bp[:, :bsz] = t_mat[s0:s1, s0:s1].T
            blks.append((bsz, npad, _f64(bp)))
        return {"kind": "parity_self", "slices": par_slices, "blocks_t": blks}
    u, sv, vt = np.linalg.svd(t_mat, full_matrices=False)
    s0v = float(sv[0]) if (len(sv) and sv[0] > 0) else 1.0
    rk = max(1, int(np.sum(sv > svd_tol * s0v)))
    rp, mp = ((rk + 15) // 16) * 16, ((nm + 15) // 16) * 16
    vp, usp = np.zeros((nm, rp)), np.zeros((rp, mp))
    vp[:, :rk], usp[:rk, :nm] = vt[:rk].T, (u[:, :rk] * sv[None, :rk]).T
    return {"kind": "svd", "rank": rk, "r_pad": rp, "m_pad": mp,
            "V_pad": _f64(vp), "US_pad": _f64(usp)}
def build_proxy_list1_plan(
    partition: BoxPartition, *, tol: float = 1e-6,
    kernel_type: KernelKind = "laplace", param: float = 0.0,
    window_kind: WindowKind = "pswf0", r_cut_ratio: float | None = None,
    q_ord: int | None = None, beta: float | None = None,
    poly_deg: int | None = None, sub_div: int = 2,
) -> ProxyWindowedList1Plan:
    """Build :math:`B_d` Orbit-SVD smooth tables and micro-core sub-cells."""
    t0, dim, h = time.perf_counter(), partition.dim, partition.h
    sel = _w.select_window_parameters(
        dim, tol, kernel_type=kernel_type, param_h=abs(param) * h,
        window_kind=window_kind,
    )
    rr = sel.r_cut_ratio if r_cut_ratio is None else float(r_cut_ratio)
    eq = sel.q_ord if q_ord is None else int(q_ord)
    if not (0.0 < rr <= 1.0) or eq < 1:
        raise ValueError(f"Invalid proxy params: r_cut_ratio={rr!r}, q_ord={eq!r}")
    if eq**dim > MAX_PROXY_NODAL_POINTS:
        raise ValueError(
            f"q_ord**dim={eq**dim} exceeds MAX_PROXY_NODAL_POINTS="
            f"{MAX_PROXY_NODAL_POINTS}"
        )
    r_cut = rr * h
    win = _w.build_window_split(
        dim=dim, kernel_type=kernel_type, r_cut=r_cut, window_kind=window_kind,
        beta=sel.beta if beta is None else float(beta), param=param,
        poly_deg=sel.poly_deg if poly_deg is None else int(poly_deg),
    )
    modes = build_ball_modes(dim, eq)
    m_ax, par = (tuple(_i32(modes[:, a]) for a in range(dim)),
                 np.zeros(len(modes), np.int64))
    for a in range(dim):
        par = (par << 1) | (modes[:, a] & 1)
    psl = [(int(i[0]), int(i[-1]) + 1)
           for p in range(1 << dim) if len(i := np.where(par == p)[0])]
    creps = [tuple([1] * k + [0] * (dim - k)) for k in range(dim + 1)]
    zoff = (0,) * dim
    cgrp: dict[tuple[int, ...], list[dict[str, Any]]] = {
        c: [] for c in creps if c != zoff
    }
    for off, (si, ti) in partition.offset_pairs.items():
        if off != zoff and len(si):
            c, perm, sg = canonical_bd_offset(off)
            fp, fs, ip, isg = _mode_perm_and_signs(modes, perm, sg)
            cgrp[c].append({"off": off, "s_idx": si, "t_idx": ti, "fwd_perm": fp,
                            "fwd_sgn": fs, "inv_perm": ip, "inv_sgn": isg})
    g0 = 0.5 * h * np.stack([m.ravel() for m in np.meshgrid(
        *([np.asarray(chebpts1(eq), float)] * dim), indexing="ij"
    )], -1)
    cops: dict[tuple[int, ...], dict[str, Any]] = {}
    for c in creps:
        if (is_s := c == zoff) or cgrp[c]:
            tn = win.eval_smooth(cdist(g0, g0 + h * np.array(c, float)[None]))
            ent: dict[str, Any] = {
                "is_complex": win.is_complex,
                "re": _pack_orbit_block(
                    _project_nodal_to_modes(np.real(tn), dim, eq, modes),
                    psl, is_s, 0.25 * tol,
                ),
            }
            if win.is_complex:
                ent["im"] = _pack_orbit_block(
                    _project_nodal_to_modes(np.imag(tn), dim, eq, modes),
                    psl, is_s, 0.25 * tol,
                )
            cops[c] = ent
    return ProxyWindowedList1Plan(
        dim, float(tol), float(r_cut), int(eq), win, modes, m_ax, cops, cgrp,
        _build_subcell_grid(partition, r_cut=r_cut, sub_div=sub_div),
        (time.perf_counter() - t0) * 1e3,
    )
def _run_gemm_dense(
    ma: np.ndarray, mb: np.ndarray, *, backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None = None, transform: str = "auto",
) -> np.ndarray:
    a, b = _f64(ma), _f64(mb)
    mr, kc, nc = a.shape[0], a.shape[1], b.shape[1]
    if backend == "loopty-c":
        out = np.empty((mr, nc))
        if mr >= 6 and nc >= 16 and (nc % 16 == 0):
            ng, mm = mr // 6, (mr // 6) * 6
            _k.compile_tiled_gemm_c("float64", 6, 16)(
                nc // 16, a[:mm].reshape(ng, 6, kc), b, out[:mm].reshape(ng, 6, nc)
            )
            if mm < mr:
                _k.compile_dense_gemm_c("float64")(a[mm:], b, out[mm:])
        else:
            _k.compile_dense_gemm_c("float64")(a, b, out)
        return out
    assert queue is not None
    cd = _kk._require_pyopencl()[1].empty(queue, (mr, nc), dtype=np.float64)
    _k.launch_opencl_2d(
        _k.unified_dense_gemm_schedule, queue, transform, nc, mr,
        np.dtype(np.float64),
        {"mat_a": _k.to_cl(queue, a), "mat_b": _k.to_cl(queue, b), "mat_c": cd},
    ).wait()
    return np.asarray(to_host(queue, cd), float)
def _apply_real_smooth_orbits_mrhs(
    q_all: np.ndarray, plan: ProxyWindowedList1Plan, op_key: Literal["re", "im"],
    *, backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None, transform: str,
) -> np.ndarray:
    nr, nb, nm = q_all.shape
    u_all, sop = np.zeros((nr, nb, nm)), plan.canon_ops[(0,) * plan.dim][op_key]
    qf, uf = q_all.reshape(nr * nb, nm), u_all.reshape(nr * nb, nm)
    for (s0, s1), (bsz, _, bp) in zip(sop["slices"], sop["blocks_t"], strict=True):
        uf[:, s0:s1] += _run_gemm_dense(
            qf[:, s0:s1], bp, backend=backend, queue=queue, transform=transform
        )[:, :bsz]
    if backend == "loopty-c":
        gc, sc = (_k.compile_orbit_gather_c("float64"),
                  _k.compile_orbit_scatter_c("float64"))
        for c, ops in plan.canon_groups.items():
            if not ops:
                continue
            cop = plan.canon_ops[c][op_key]
            tot = nr * sum(len(o["s_idx"]) for o in ops)
            xp, off_p, sl = np.empty((tot, nm)), 0, []
            for r in range(nr):
                for o in ops:
                    ni = len(o["s_idx"])
                    gc(q_all[r], o["s_idx"], o["fwd_perm"], o["fwd_sgn"],
                       xp[off_p : off_p + ni])
                    sl.append((r, off_p, off_p + ni, o))
                    off_p += ni
            zp = _run_gemm_dense(xp, cop["V_pad"], backend="loopty-c")
            yu = _f64(_run_gemm_dense(zp, cop["US_pad"], backend="loopty-c")[:, :nm])
            for r, p0, p1, o in sl:
                sc(yu[p0:p1], o["t_idx"], o["inv_perm"], o["inv_sgn"], u_all[r])
        return u_all
    assert queue is not None
    _, cla = _kk._require_pyopencl()
    dt, cl_ = np.dtype(np.float64), lambda a: _k.to_cl(queue, a)
    l2 = lambda fn, n0, n1, a: _k.launch_opencl_2d(  # noqa: E731
        fn, queue, transform, n0, n1, dt, a
    ).wait()
    for r in range(nr):
        qd, ud = cl_(q_all[r]), cl_(u_all[r])
        for c, ops in plan.canon_groups.items():
            if not ops:
                continue
            cop = plan.canon_ops[c][op_key]
            vd, usd = cl_(cop["V_pad"]), cl_(cop["US_pad"])
            for o in ops:
                ni = len(o["s_idx"])
                xd, zd, yd = (cla.empty(queue, (ni, s), dtype=dt)
                              for s in (nm, cop["r_pad"], cop["m_pad"]))
                l2(_k.unified_orbit_gather_schedule, nm, ni, {
                    "q_in": qd, "sbox_idx": cl_(o["s_idx"]),
                    "perm": cl_(o["fwd_perm"]), "sgn": cl_(o["fwd_sgn"]),
                    "x_pack": xd,
                })
                l2(_k.unified_dense_gemm_schedule, cop["r_pad"], ni,
                   {"mat_a": xd, "mat_b": vd, "mat_c": zd})
                l2(_k.unified_dense_gemm_schedule, cop["m_pad"], ni,
                   {"mat_a": zd, "mat_b": usd, "mat_c": yd})
                l2(_k.unified_orbit_scatter_schedule, nm, ni, {
                    "y_pack": cl_(np.asarray(to_host(queue, yd))[:, :nm]),
                    "tbox_idx": cl_(o["t_idx"]), "inv_perm": cl_(o["inv_perm"]),
                    "inv_sgn": cl_(o["inv_sgn"]), "u_out": ud,
                })
        u_all[r] = np.asarray(to_host(queue, ud), float)
    return u_all
def build_cheb_tables_c(part: BoxPartition, q_ord: int) -> tuple[np.ndarray, ...]:
    """Evaluate per-axis 1D Chebyshev tables ``T_0..T_{q-1}`` once per point."""
    n_pts, ihh = len(part.pts_sorted), np.float64(2.0 / part.h)
    fn, tabs = _k.compile_cheb_table_c(q_ord, "float64"), []
    for a in range(part.dim):
        tx = np.empty((n_pts, q_ord))
        fn(part.pts_axes[a], _f64(part.box_centers[:, a]), part.pt_box, ihh,
           np.float64(1.0), np.float64(2.0), tx)
        tabs.append(tx)
    return tuple(tabs)
def _run_cheb_mode_op(
    part: BoxPartition, m_ax: tuple[np.ndarray, ...], q_ord: int, w_r: np.ndarray,
    *, u_m: np.ndarray | None = None, k0: float = 0.0,
    backend: Literal["loopty-c", "opencl"], queue: cl.CommandQueue | None,
    transform: str, cheb_tables: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    dim, nb, nm, is_ant = part.dim, part.n_boxes, len(m_ax[0]), u_m is None
    if backend == "loopty-c":
        tabs = (build_cheb_tables_c(part, q_ord)
                if cheb_tables is None else cheb_tables)
        wr = Rows(_f64(w_r), offsets=part.box_offsets)
        if is_ant:
            out = np.empty((nb, nm))
            _k.compile_anterpolate_tab_c(dim, "float64")(
                *tabs[:dim], wr, part.box_pids, *m_ax[:dim], np.float64(0.0), out
            )
            return out
        assert u_m is not None
        out = np.empty(len(w_r))
        _k.compile_interpolate_tab_c(dim, "float64")(
            *tabs[:dim], wr, part.box_pids, *m_ax[:dim], np.float64(k0), _f64(u_m),
            Rows(out, offsets=part.box_offsets),
        )
        return out
    assert queue is not None
    dt, cla = np.dtype(np.float64), _kk._require_pyopencl()[1]
    cl_ = lambda a: _k.to_cl(queue, a)  # noqa: E731
    od, ct = cl_(part.box_offsets), np.zeros((3, nb))
    ct[:dim] = part.box_centers.T
    args: dict[str, Any] = {
        "pts": cl_(_k._pad3_stack(part.pts_axes, np.float64)),
        "weights": Rows(cl_(w_r), offsets=od),
        "box_pids": Rows(cl_(np.asarray(part.box_pids.values)), offsets=od),
        "box_centers": cl_(ct), "modes": cl_(_k._pad3_stack(m_ax, np.int32)),
        "inv_half_h": np.float64(2.0 / part.h),
    }
    if is_ant:
        od_arr = cla.empty(queue, (nb, nm), dtype=dt)
        args["q_out"] = od_arr
        _k.launch_opencl_2d(
            lambda tk, wg=32, owg=1: _k.unified_anterpolate_schedule(
                dim, q_ord, tk, wg, owg
            ), queue, transform, nm, nb, dt, args,
        ).wait()
    else:
        assert u_m is not None
        od_arr = cla.empty(queue, (len(w_r),), dtype=dt)
        args.update(k_smooth_zero=np.float64(k0), u_modes_t=cl_(_f64(u_m.T)),
                    pot_out=Rows(od_arr, offsets=od))
        _k.launch_opencl_1d(
            _k.unified_interpolate_schedule(
                dim, q_ord, transform="cpu" if transform == "auto" else transform
            ), queue, dt, args,
        ).wait()
    return np.asarray(to_host(queue, od_arr), float)
def _run_microcore_real(
    plan: ProxyWindowedList1Plan, w_r: np.ndarray, pot_in: np.ndarray, *,
    backend: Literal["loopty-c", "opencl"], queue: cl.CommandQueue | None,
    transform: str, precision: Literal["fp64", "fp32"] = "fp64",
) -> np.ndarray:
    sc, dim, rc = plan.subcell, plan.dim, plan.r_cut
    cg, deg = sc.micro_chunks, len(plan.window.poly_coeffs)
    dt_s = ("float32" if (precision == "fp32" and backend == "loopty-c")
            else "float64")
    dt = np.dtype(dt_s)
    params = np.array([
        0.0, 1.0 / (rc * rc) if dim == 2 else 1.0 / rc, rc * rc, 0.0, 0.0, 0.0, 0.0,
        (-1.0 if dim == 2 else 1.0) / (4.0 * math.pi), _eps_r2(rc, dt_s), 1.0, 0.0,
    ], dtype=dt)
    pa = np.ascontiguousarray(plan.window.poly_coeffs, dt)
    pb = (np.ascontiguousarray(plan.window.poly_coeffs_aux, dt)
          if plan.window.poly_coeffs_aux is not None else pa)
    c_fn = (_k.compile_microcore_short_c(dim, deg, cg.blk, dt_s)
            if backend == "loopty-c" else (lambda *_: None))
    oc, _ = _run_chunked_p2p(
        cg, _k._pad3_stack(cg.chunk_axes, dt),
        np.ascontiguousarray(np.stack([pa, pb]), dt), params,
        np.ascontiguousarray(w_r[sc.order_c]),
        pot_init=np.ascontiguousarray(pot_in[sc.order_c]), has_im=False,
        backend=backend, queue=queue, transform=transform, dt=dt, c_kernel=c_fn,
        ocl_sched_fn=lambda tk, wg=32, owg=1: _k.unified_microcore_short_schedule(
            dim, deg, tk, wg, owg
        ),
    )
    return _f64(oc[sc.inv_order_c])
def apply_proxy_list1(
    partition: BoxPartition, plan: ProxyWindowedList1Plan,
    weights_sorted: np.ndarray, *,
    backend: Literal["loopty-c", "opencl"] = "loopty-c",
    queue: cl.CommandQueue | None = None, transform: str = "auto",
    exclude_self: bool = True, precision: Literal["fp64", "fp32"] = "fp64",
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate List-1 potentials via proxy-volume + micro-core short P2P."""
    _check_ocl(backend, queue, "apply_proxy_list1")
    is_m = weights_sorted.ndim == 2
    w2 = weights_sorted if is_m else weights_sorted[:, None]
    nr, cw, ck = w2.shape[1], bool(np.iscomplexobj(w2)), plan.window.is_complex
    k0 = plan.window.k_smooth_zero if exclude_self else 0.0
    t0, wre, wim = (time.perf_counter(), _f64(np.real(w2)),
                    _f64(np.imag(w2)) if cw else None)
    tabs = (build_cheb_tables_c(partition, plan.q_ord)
            if backend == "loopty-c" else None)
    kw = {"backend": backend, "queue": queue, "transform": transform}
    ant = lambda wa: np.stack([  # noqa: E731
        _run_cheb_mode_op(partition, plan.mode_axes, plan.q_ord, _f64(wa[:, r]),
                          cheb_tables=tabs, **kw) for r in range(nr)
    ])
    qre, qim = ant(wre), (ant(wim) if wim is not None else None)
    t1 = time.perf_counter()
    ure = _apply_real_smooth_orbits_mrhs(qre, plan, "re", **kw)
    uim = _apply_real_smooth_orbits_mrhs(qre, plan, "im", **kw) if ck else None
    if qim is not None:
        uir = _apply_real_smooth_orbits_mrhs(qim, plan, "re", **kw)
        uim = uir if uim is None else (uim + uir)
        if ck:
            ure = ure - _apply_real_smooth_orbits_mrhs(qim, plan, "im", **kw)
    t2, kzr, kzi = time.perf_counter(), float(np.real(k0)), float(np.imag(k0))
    intp = lambda wa, ua, kz: np.column_stack([  # noqa: E731
        _run_cheb_mode_op(partition, plan.mode_axes, plan.q_ord, _f64(wa[:, r]),
                          u_m=ua[r], k0=kz, cheb_tables=tabs, **kw)
        for r in range(nr)
    ])
    pre = intp(wre, ure, kzr) + (
        kzi * wim if (wim is not None and kzi != 0.0) else 0
    )
    pim = None
    if uim is not None:
        pim = intp(wre if wim is None else wim, uim, kzi if wim is None else kzr)
        if wim is not None and kzi != 0.0:
            pim = pim - kzi * wre
    t3 = time.perf_counter()
    mic = lambda wa, pa: _run_microcore_real(  # noqa: E731
        plan, wa if is_m else _f64(wa[:, 0]), pa if is_m else _f64(pa[:, 0]),
        precision=precision, **kw,
    )
    pre_o = mic(wre, pre)
    pim_o = None if pim is None else (
        mic(wim, pim) if wim is not None else (pim if is_m else _f64(pim[:, 0]))
    )
    t4 = time.perf_counter()
    pot = (pre_o + 1j * pim_o) if pim_o is not None else pre_o
    if not exclude_self:
        if plan.dim != 1:
            raise ValueError("exclude_self=False is only defined for dim=1")
        pot = (pot + float(np.real(plan.window.eval_short(np.array([0.0]))[0]))
               * weights_sorted)
    return pot, {
        "anterp_ms": (t1 - t0) * 1e3, "smooth_orbit_ms": (t2 - t1) * 1e3,
        "interp_ms": (t3 - t2) * 1e3, "micro_p2p_ms": (t4 - t3) * 1e3,
        "total_list1_ms": (t4 - t0) * 1e3,
    }
__all__ = [
    "MAX_PROXY_NODAL_POINTS", "VALID_LIST1_MODES", "BoxPartition",
    "ChunkedPointGrid", "List1Mode", "ProxyWindowedList1Plan", "SubCellGrid",
    "apply_direct_list1", "apply_proxy_list1", "build_ball_modes",
    "build_box_partition", "build_cheb_tables_c", "build_proxy_list1_plan",
    "canonical_bd_offset", "select_list1_mode",
]
