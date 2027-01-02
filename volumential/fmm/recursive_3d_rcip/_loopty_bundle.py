# SPDX-License-Identifier: MIT
"""Single-``cc`` Loopty ``StageBundle`` and dispatch helpers for 2D/3D RCIP."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from loopty import Schedule

from . import _loopty_kernels as _lk
from volumential.fmm._bie_common.dispatch import (
    DEFAULT_EXTRA_CFLAGS,
    as_f64,
    as_i32,
    compile_stage_bundle,
)


_PDE_CODE: dict[str, int] = {"laplace": 0, "yukawa": 1, "helmholtz": 2}
_WAIVE_I = "each target index i writes strictly disjoint output row slices"
_WAIVE_IJ = "each outer index i writes strictly disjoint out[i, :, :] slices"
_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {
    "initialized": False, "bundle": None, "cc_invocations": 0,
}

def build_rcip_stage_schedules(*, target: str = "c") -> dict[str, Schedule]:
    """Build checked Loopty :class:`~loopty.Schedule`s for all 14 RCIP stages."""
    f64, c128, i32 = np.float64, np.complex128, np.int32
    r3 = {"T": f64, "TC": f64, "I32": i32, "is_helm": False}
    h3 = {"T": f64, "TC": c128, "I32": i32, "is_helm": True}
    f_i = {"T": f64, "I32": i32}
    stages: dict[str, Schedule] = {}
    for nm, knl, kw, lp, sc in (
        ("dlp_3d_real", _lk.dlp_3d_block_knl, r3, "i", False),
        ("dlp_3d_helm", _lk.dlp_3d_block_knl, h3, "i", True),
        ("dlp_3d_mv_real", _lk.dlp_3d_matvec_knl, r3, "i", False),
        ("dlp_3d_mv_helm", _lk.dlp_3d_matvec_knl, h3, "i", True),
        ("dlp_2d_lap", _lk.dlp_2d_laplace_knl, {"T": f64}, "i", False),
        ("panel_2d_lap", _lk.eval_panel_2d_laplace_knl, f_i, "i", False),
        ("far_dir_diff_2d", _lk.far_dirichlet_diff_2d_knl, {"T": f64}, "i", False),
        ("dlp_axi_real", _lk.dlp_axi_3d_knl, r3, "ip", False),
        ("dlp_axi_helm", _lk.dlp_axi_3d_knl, h3, "ip", True),
    ):
        s = Schedule(knl.specialize(**kw), target=target)
        s = s.split_complex() if sc else s
        stages[nm] = (
            s.parallel(s.loop(lp)).with_host_isa() if target == "c"
            else (s.on_groups(s.loop(lp), axis=0) if target == "opencl" else s)
        )
    for nm, knl, kw, rsn in (
        ("tsinh_3d_real", _lk.bilinear_face_tsinh_knl, r3, _WAIVE_IJ),
        ("tsinh_3d_helm", _lk.bilinear_face_tsinh_knl, h3, _WAIVE_IJ),
        ("cp_flat_3d", _lk.closest_point_flat_quad_knl, {"T": f64}, _WAIVE_I),
        ("cp_bilin_3d", _lk.closest_point_bilinear_quad_knl, f_i, _WAIVE_I),
        ("bary_batch", _lk.barycentric_lagrange_batch_knl, {"T": f64}, _WAIVE_IJ),
    ):
        s = Schedule(knl.specialize(**kw), target=target)
        stages[nm] = (
            s.parallelize_disjoint("i", waive_reason=rsn) if target == "c" else s
        )
    return stages

def get_rcip_stage_bundle() -> Any | None:
    """Compile (once, 1 ``cc`` call, disk-cached) and return the RCIP bundle."""
    if _BUNDLE_STATE["initialized"]:
        return _BUNDLE_STATE["bundle"]
    with _BUNDLE_LOCK:
        if not _BUNDLE_STATE["initialized"]:
            compiled, _ = compile_stage_bundle(
                build_rcip_stage_schedules(target="c"),
                name="volumential_rcip_edge_v5", extra_flags=DEFAULT_EXTRA_CFLAGS,
            )
            if compiled is not None:
                _BUNDLE_STATE["cc_invocations"] = 1
            _BUNDLE_STATE["bundle"], _BUNDLE_STATE["initialized"] = compiled, True
        return _BUNDLE_STATE["bundle"]

def rcip_bundle_available() -> bool:
    """Return ``True`` when the compiled Loopty RCIP StageBundle is available."""
    return get_rcip_stage_bundle() is not None

def _bdim(n: int, min_cap: int = 16) -> int:
    if n <= min_cap:
        return min_cap
    return (1 << (n - 1).bit_length()) if n <= 512 else ((n + 255) // 256) * 256

def _pad0(arr: np.ndarray, cap: int, fill: float | int = 0.0) -> np.ndarray:
    if (n := arr.shape[0]) == cap:
        return arr
    out = np.empty((cap, *arr.shape[1:]), dtype=arr.dtype)
    out[:n], out[n:] = arr, fill
    return out

def _pf(arr: np.ndarray, cap: int, fill: float = 0.0) -> np.ndarray:
    return _pad0(as_f64(arr), cap, fill)

def _trim(arr: np.ndarray, n: int) -> np.ndarray:
    return arr if arr.shape[0] == n else arr[:n].copy()

def _rmode(pde: str, diff_only: bool) -> int:
    return 2 if (pde == "yukawa" and diff_only) else int(pde == "yukawa")

def _pdt(pde: str) -> type:
    return np.complex128 if pde == "helmholtz" else np.float64

def _call_split(
    b: Any, nm_r: str, nm_h: str, is_h: bool, shape: tuple[int, ...],
    args: tuple[Any, ...], n_trim: int | None = None,
) -> np.ndarray:
    out_re = np.empty(shape, np.float64)
    if is_h:
        out_im = np.empty(shape, np.float64)
        b[nm_h](*args, out_re, out_im)
        res = out_re + 1j * out_im
        return res if n_trim is None else res[:n_trim].copy()
    b[nm_r](*args, out_re)
    return out_re if n_trim is None else _trim(out_re, n_trim)

def eval_dlp_3d_block_loopty(
    xt: np.ndarray, xs: np.ndarray, nrm: np.ndarray, ws: np.ndarray,
    pde: str, param: float, *, scale: float = 1.0, diff_only: bool = False,
) -> np.ndarray | None:
    """Evaluate weighted 3D DLP ``(nt, ns)`` matrix via Loopty StageBundle."""
    if (b := get_rcip_stage_bundle()) is None or pde not in _PDE_CODE:
        return None
    nt_v, ns_v, is_h = len(xt), len(xs), pde == "helmholtz"
    if nt_v == 0 or ns_v == 0:
        return np.zeros((nt_v, ns_v), _pdt(pde))
    cap_t = _bdim(nt_v, 16)
    args = (
        _pf(xt.reshape(nt_v, 3), cap_t), as_f64(xs).reshape(ns_v, 3),
        as_f64(nrm).reshape(ns_v, 3), as_f64(ws).reshape(ns_v),
        float(param), float(scale),
        int(diff_only) if is_h else _rmode(pde, diff_only),
    )
    return _call_split(
        b, "dlp_3d_real", "dlp_3d_helm", is_h, (cap_t, ns_v), args, nt_v,
    )

def apply_dlp_3d_matvec_loopty(
    xt: np.ndarray, xs: np.ndarray, nrm: np.ndarray, ws: np.ndarray,
    sig: np.ndarray, pde: str, param: float, *, scale: float = 1.0,
) -> np.ndarray | None:
    """Apply matrix-free 3D DLP operator to ``sig`` of shape ``(ns, nrhs)``."""
    if (b := get_rcip_stage_bundle()) is None or pde not in _PDE_CODE:
        return None
    s2 = sig[:, None] if sig.ndim == 1 else sig
    nt_v, ns_v, nr_v = len(xt), len(xs), s2.shape[1]
    is_c = pde == "helmholtz" or np.iscomplexobj(s2)
    if nt_v == 0 or ns_v == 0 or nr_v == 0:
        z = np.zeros((nt_v, nr_v), np.complex128 if is_c else np.float64)
        return z[:, 0] if sig.ndim == 1 else z
    base = (
        as_f64(xt).reshape(nt_v, 3), as_f64(xs).reshape(ns_v, 3),
        as_f64(nrm).reshape(ns_v, 3), as_f64(ws).reshape(ns_v),
    )
    out_re = np.zeros((nt_v, nr_v), np.float64)
    if pde == "helmholtz":
        out_im = np.zeros((nt_v, nr_v), np.float64)
        b["dlp_3d_mv_helm"](
            *base, as_f64(np.real(s2)), as_f64(np.imag(s2)),
            float(param), float(scale), 0, out_re, out_im,
        )
        res: np.ndarray = out_re + 1j * out_im
    else:
        iy = int(pde == "yukawa")
        b["dlp_3d_mv_real"](
            *base, as_f64(np.real(s2)), float(param), float(scale), iy, out_re,
        )
        if np.iscomplexobj(s2):
            out_im = np.zeros((nt_v, nr_v), np.float64)
            b["dlp_3d_mv_real"](
                *base, as_f64(np.imag(s2)), float(param), float(scale), iy, out_im,
            )
            res = out_re + 1j * out_im
        else:
            res = out_re
    return res[:, 0] if sig.ndim == 1 else res

def eval_bilinear_face_tsinh_3d_loopty(
    pos_t: np.ndarray, uq: np.ndarray, wuq: np.ndarray, lu: np.ndarray,
    vq: np.ndarray, wvq: np.ndarray, lv: np.ndarray, geom: np.ndarray,
    pde: str, param: float, *, scale: float = 1.0, diff_only: bool = False,
    is_flat: bool = False,
) -> np.ndarray | None:
    """Evaluate fused flat/bilinear 3D face tensor-product sinh close block."""
    if (b := get_rcip_stage_bundle()) is None or pde not in _PDE_CODE:
        return None
    nt_v, ou_v, ov_v, is_h = len(pos_t), lu.shape[2], lv.shape[2], pde == "helmholtz"
    if nt_v == 0:
        return np.zeros((0, ou_v * ov_v), _pdt(pde))
    cap_t = _bdim(nt_v, 4)
    out = np.empty((cap_t, ou_v, ov_v), _pdt(pde))
    b["tsinh_3d_helm" if is_h else "tsinh_3d_real"](
        _pf(pos_t.reshape(nt_v, 3), cap_t),
        _pf(uq, cap_t), _pf(wuq, cap_t), _pf(lu, cap_t),
        _pf(vq, cap_t), _pf(wvq, cap_t), _pf(lv, cap_t),
        as_f64(geom).reshape(5, 3), float(param), float(scale),
        int(diff_only) if is_h else _rmode(pde, diff_only), int(is_flat), out,
    )
    return out[:nt_v].reshape(nt_v, ou_v * ov_v).copy()

def closest_point_flat_quad_loopty(
    pos_t: np.ndarray, geom: np.ndarray, ua: float, ub: float, va: float, vb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute exact closest-point projection onto a flat 3D quad."""
    if (b := get_rcip_stage_bundle()) is None:
        return None
    if (nt_v := len(pos_t)) == 0:
        return (np.empty(0), np.empty(0), np.empty(0))
    cap_t = _bdim(nt_v, 16)
    uc, vc, dist = np.empty(cap_t), np.empty(cap_t), np.empty(cap_t)
    b["cp_flat_3d"](
        _pf(pos_t.reshape(nt_v, 3), cap_t), as_f64(geom).reshape(5, 3),
        float(ua), float(ub), float(va), float(vb), uc, vc, dist,
    )
    return _trim(uc, nt_v), _trim(vc, nt_v), _trim(dist, nt_v)

def closest_point_bilinear_quad_loopty(
    pos_t: np.ndarray, geom: np.ndarray, ua: float, ub: float, va: float, vb: float,
    *, n_iter: int = 6, refine_edges: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute closest-point projection onto a general bilinear 3D quad."""
    if (b := get_rcip_stage_bundle()) is None:
        return None
    if (nt_v := len(pos_t)) == 0:
        return (
            np.empty(0), np.empty(0), np.empty(0),
            np.empty((0, 3)), np.empty((0, 3)),
        )
    cap_t = _bdim(nt_v, 8)
    uc, vc, dist = np.empty(cap_t), np.empty(cap_t), np.empty(cap_t)
    ju, jv = np.empty((cap_t, 3)), np.empty((cap_t, 3))
    b["cp_bilin_3d"](
        _pf(pos_t.reshape(nt_v, 3), cap_t), as_f64(geom).reshape(5, 3),
        float(ua), float(ub), float(va), float(vb),
        int(n_iter), int(refine_edges), uc, vc, dist, ju, jv,
    )
    return (
        _trim(uc, nt_v), _trim(vc, nt_v), _trim(dist, nt_v),
        _trim(ju, nt_v), _trim(jv, nt_v),
    )

def barycentric_lagrange_batch_loopty(
    src_nodes: np.ndarray, dst_nodes_2d: np.ndarray,
) -> np.ndarray | None:
    """Evaluate batched 1D barycentric Lagrange matrices via Loopty."""
    if (b := get_rcip_stage_bundle()) is None:
        return None
    src_a, dst_a = as_f64(src_nodes).ravel(), as_f64(dst_nodes_2d)
    p, (nt_v, nq_v) = len(src_a), dst_a.shape
    if nt_v == 0 or nq_v == 0:
        return np.empty((nt_v, nq_v, p), np.float64)
    a_v, b_v = float(np.min(src_a)), float(np.max(src_a))
    sc, mid = (0.5 * (b_v - a_v) if b_v > a_v else 1.0), 0.5 * (a_v + b_v)
    src_s = as_f64((src_a - mid) / sc)
    diff = src_s[:, None] - src_s[None, :]
    np.fill_diagonal(diff, 1.0)
    cap_t = _bdim(nt_v, 4)
    out = np.empty((cap_t, nq_v, p), np.float64)
    b["bary_batch"](
        src_s, as_f64(1.0 / np.prod(diff, axis=1)), mid, 1.0 / sc,
        _pad0(dst_a, cap_t), out,
    )
    return _trim(out, nt_v)

def eval_dlp_2d_laplace_loopty(
    xt: np.ndarray, xs: np.ndarray, nrm: np.ndarray,
    ws: np.ndarray | None = None, *, scale: float = 1.0,
) -> np.ndarray | None:
    """Evaluate weighted 2D Laplace DLP ``(nt, ns)`` matrix via Loopty."""
    if (b := get_rcip_stage_bundle()) is None:
        return None
    nt_v, ns_v = len(xt), len(xs)
    if nt_v == 0 or ns_v == 0:
        return np.zeros((nt_v, ns_v), np.float64)
    cap_t, cap_s = _bdim(nt_v, 16), _bdim(ns_v, 16)
    ws_r = np.ones(ns_v) if ws is None else as_f64(ws).ravel()
    out = np.empty((cap_t, cap_s), np.float64)
    b["dlp_2d_lap"](
        _pf(xt.reshape(nt_v, 2), cap_t), _pf(xs.reshape(ns_v, 2), cap_s),
        _pf(nrm.reshape(ns_v, 2), cap_s), _pad0(ws_r, cap_s), float(scale), out,
    )
    return out if (cap_t == nt_v and cap_s == ns_v) else out[:nt_v, :ns_v].copy()

def accum_panel_2d_laplace_loopty(
    zt: np.ndarray, ct: np.ndarray, ot: np.ndarray,
    yz: np.ndarray, yc: np.ndarray, yoff: np.ndarray, ny: np.ndarray,
    wv: np.ndarray, *, is_dirichlet: bool, compute_grad: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None:
    """Accumulate 2D Laplace potential (and gradient) without dense blocks."""
    nt_v, ns_v = len(zt), len(yz)
    if (b := get_rcip_stage_bundle()) is None or nt_v * ns_v < 512:
        return None
    cap_t, cap_s = _bdim(nt_v, 16), _bdim(ns_v, 32)
    geom = (
        _pf(np.real(zt), cap_t), _pf(np.imag(zt), cap_t),
        _pad0(as_i32(ct), cap_t, -1),
        _pf(np.real(ot), cap_t), _pf(np.imag(ot), cap_t),
        _pf(np.real(yz), cap_s), _pf(np.imag(yz), cap_s),
        _pad0(as_i32(yc), cap_s, -2),
        _pf(np.real(yoff), cap_s), _pf(np.imag(yoff), cap_s),
        _pf(np.real(ny), cap_s), _pf(np.imag(ny), cap_s),
    )

    def _run(wp: np.ndarray):
        p, gx, gy = np.zeros(cap_t), np.zeros(cap_t), np.zeros(cap_t)
        b["panel_2d_lap"](
            *geom, _pf(wp, cap_s), int(is_dirichlet), int(compute_grad), p, gx, gy,
        )
        return p[:nt_v], gx[:nt_v], gy[:nt_v]

    pr, gxr, gyr = _run(np.real(wv))
    if not np.iscomplexobj(wv):
        return (
            (pr.copy(), gxr.copy(), gyr.copy())
            if compute_grad else (pr.copy(), None, None)
        )
    pi, gxi, gyi = _run(np.imag(wv))
    return (
        (pr + 1j * pi, gxr + 1j * gxi, gyr + 1j * gyi)
        if compute_grad else (pr + 1j * pi, None, None)
    )

def eval_far_dirichlet_diff_2d_loopty(
    dz: np.ndarray, d0: np.ndarray, y_tang: np.ndarray, wv: np.ndarray,
) -> np.ndarray | None:
    """Evaluate 2D Laplace far Dirichlet difference without dense blocks."""
    if (b := get_rcip_stage_bundle()) is None:
        return None
    nt_v, ns_v, is_c = len(dz), len(d0), np.iscomplexobj(wv)
    if nt_v == 0 or ns_v == 0:
        return np.zeros(nt_v, np.complex128 if is_c else np.float64)
    cap_t, cap_s = _bdim(nt_v, 16), _bdim(ns_v, 32)
    geom = (
        _pf(np.real(dz), cap_t), _pf(np.imag(dz), cap_t),
        _pf(np.real(d0), cap_s, 1.0), _pf(np.imag(d0), cap_s),
        _pf(np.real(y_tang), cap_s), _pf(np.imag(y_tang), cap_s),
    )

    def _run(wp: np.ndarray) -> np.ndarray:
        out = np.zeros(cap_t)
        b["far_dir_diff_2d"](*geom, _pf(wp, cap_s), out)
        return out[:nt_v]

    out_r = _run(np.real(wv))
    return (out_r + 1j * _run(np.imag(wv))) if is_c else out_r.copy()

def eval_dlp_axi_3d_loopty(
    rt: float, zt: float, rs: np.ndarray, zs: np.ndarray,
    nrs: np.ndarray, nzs: np.ndarray, js: np.ndarray, wu: np.ndarray,
    dphi: np.ndarray, wphi: np.ndarray, pde: str, param: float, *,
    scale: float = 1.0,
) -> np.ndarray | None:
    """Evaluate weighted 3D axisymmetric DLP ``(n_phi, n_u)`` via Loopty."""
    if (b := get_rcip_stage_bundle()) is None or pde not in _PDE_CODE:
        return None
    np_v, nu_v = len(dphi), len(rs)
    if np_v == 0 or nu_v == 0:
        return np.zeros((np_v, nu_v), _pdt(pde))
    if np_v * nu_v < 1024:
        return None
    args = (
        float(rt), float(zt), as_f64(rs).ravel(), as_f64(zs).ravel(),
        as_f64(nrs).ravel(), as_f64(nzs).ravel(), as_f64(js).ravel(),
        as_f64(wu).ravel(), as_f64(dphi).ravel(), as_f64(wphi).ravel(),
        float(param), float(scale), int(pde == "yukawa"),
    )
    return _call_split(
        b, "dlp_axi_real", "dlp_axi_helm", pde == "helmholtz", (np_v, nu_v), args,
    )
