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


def build_rcip_stage_schedules(*, target: str = "c") -> dict[str, Schedule]:
    """Build checked Loopty :class:`~loopty.Schedule`s for all 15 RCIP stages."""
    stages: dict[str, Schedule] = {}

    def _poly(knl: Any, loop_name: str) -> Schedule:
        """Schedule a polyhedral kernel for *target*."""
        s = Schedule(knl, target=target)
        if target == "c":
            s = s.parallel(s.loop(loop_name)).with_host_isa()
        elif target == "opencl":
            s = s.on_groups(s.loop(loop_name), axis=0)
        return s

    def _nonpoly(knl: Any, loop_name: str, reason: str) -> Schedule:
        """Schedule a non-polyhedral kernel with disjoint outer parallelism."""
        s = Schedule(knl, target=target)
        if target == "c":
            s = s.parallelize_disjoint(loop_name, waive_reason=reason)
        return s

    stages["dlp_3d_real"] = _poly(
        _lk.dlp_3d_real_block_knl.specialize(T=np.float64, I32=np.int32), "i",
    )
    stages["dlp_3d_helm"] = _poly(
        _lk.dlp_3d_helm_block_knl.specialize(T=np.float64, I32=np.int32), "i",
    )
    stages["dlp_3d_mv_real"] = _poly(
        _lk.dlp_3d_real_matvec_knl.specialize(T=np.float64, I32=np.int32), "i",
    )
    stages["dlp_3d_mv_helm"] = _poly(
        _lk.dlp_3d_helm_matvec_knl.specialize(T=np.float64), "i",
    )
    stages["tsinh_3d_real"] = _nonpoly(
        _lk.bilinear_face_tsinh_real_knl.specialize(T=np.float64, I32=np.int32),
        "i",
        _WAIVE_IJ,
    )
    stages["tsinh_3d_helm"] = _nonpoly(
        _lk.bilinear_face_tsinh_helm_knl.specialize(T=np.float64, I32=np.int32),
        "i",
        _WAIVE_IJ,
    )
    stages["cp_flat_3d"] = _nonpoly(
        _lk.closest_point_flat_quad_knl.specialize(T=np.float64),
        "i",
        _WAIVE_I,
    )
    stages["cp_bilin_3d"] = _nonpoly(
        _lk.closest_point_bilinear_quad_knl.specialize(T=np.float64, I32=np.int32),
        "i",
        _WAIVE_I,
    )
    stages["bary_batch"] = _nonpoly(
        _lk.barycentric_lagrange_batch_knl.specialize(T=np.float64),
        "i",
        _WAIVE_IJ,
    )
    stages["dlp_2d_lap"] = _poly(
        _lk.dlp_2d_laplace_knl.specialize(T=np.float64), "i",
    )
    stages["panel_2d_dlp"] = _poly(
        _lk.eval_panel_2d_laplace_dlp_knl.specialize(T=np.float64, I32=np.int32),
        "i",
    )
    stages["panel_2d_slp"] = _poly(
        _lk.eval_panel_2d_laplace_slp_knl.specialize(T=np.float64, I32=np.int32),
        "i",
    )
    stages["far_dir_diff_2d"] = _poly(
        _lk.far_dirichlet_diff_2d_knl.specialize(T=np.float64), "i",
    )
    stages["dlp_axi_real"] = _poly(
        _lk.dlp_axi_3d_real_knl.specialize(T=np.float64, I32=np.int32), "ip",
    )
    stages["dlp_axi_helm"] = _poly(
        _lk.dlp_axi_3d_helm_knl.specialize(T=np.float64), "ip",
    )
    return stages


_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {
    "initialized": False,
    "bundle": None,
    "cc_invocations": 0,
}


def get_rcip_stage_bundle() -> Any | None:
    """Compile (once, 1 ``cc`` call, disk-cached) and return the RCIP bundle."""
    if _BUNDLE_STATE["initialized"]:
        return _BUNDLE_STATE["bundle"]
    with _BUNDLE_LOCK:
        if _BUNDLE_STATE["initialized"]:
            return _BUNDLE_STATE["bundle"]
        stages = build_rcip_stage_schedules(target="c")
        compiled, _ = compile_stage_bundle(
            stages,
            name="volumential_rcip_edge_v4",
            extra_flags=DEFAULT_EXTRA_CFLAGS,
        )
        if compiled is not None:
            _BUNDLE_STATE["cc_invocations"] = 1
        _BUNDLE_STATE["bundle"] = compiled
        _BUNDLE_STATE["initialized"] = True
        return compiled


def _bucket_dim(n: int, min_cap: int = 16) -> int:
    """Round *n* up to a small capacity bucket so CallPlan hits C fast path."""
    if n <= min_cap:
        return min_cap
    if n <= 512:
        return 1 << (n - 1).bit_length()
    return ((n + 255) // 256) * 256


def _pad_axis0(
    arr: np.ndarray, cap: int, fill_value: float | int = 0.0,
) -> np.ndarray:
    """Zero- or constant-pad *arr* along axis 0 to *cap* rows."""
    n = arr.shape[0]
    if n == cap:
        return arr
    out = np.empty((cap, *arr.shape[1:]), dtype=arr.dtype)
    out[:n] = arr
    out[n:] = fill_value
    return out


def rcip_bundle_available() -> bool:
    """Return ``True`` when the compiled Loopty RCIP StageBundle is available."""
    return get_rcip_stage_bundle() is not None


# ---------------------------------------------------------------------------
# Contiguous Dispatch Helpers
# ---------------------------------------------------------------------------


def eval_dlp_3d_block_loopty(
    xt: np.ndarray,
    xs: np.ndarray,
    nrm: np.ndarray,
    ws: np.ndarray,
    pde: str,
    param: float,
    *,
    scale: float = 1.0,
    diff_only: bool = False,
) -> np.ndarray | None:
    """Evaluate weighted 3D DLP ``(nt, ns)`` matrix via Loopty StageBundle."""
    bundle = get_rcip_stage_bundle()
    if bundle is None or pde not in _PDE_CODE:
        return None
    nt_v, ns_v = len(xt), len(xs)
    if nt_v == 0 or ns_v == 0:
        dt = np.complex128 if pde == "helmholtz" else np.float64
        return np.zeros((nt_v, ns_v), dtype=dt)
    cap_t = _bucket_dim(nt_v, 16)
    xt_c = _pad_axis0(as_f64(xt).reshape(nt_v, 3), cap_t)
    xs_c = as_f64(xs).reshape(ns_v, 3)
    nrm_c = as_f64(nrm).reshape(ns_v, 3)
    ws_c = as_f64(ws).reshape(ns_v)
    out_re = np.empty((cap_t, ns_v), dtype=np.float64)
    if pde == "helmholtz":
        out_im = np.empty((cap_t, ns_v), dtype=np.float64)
        bundle["dlp_3d_helm"](
            xt_c, xs_c, nrm_c, ws_c,
            float(param), float(scale), 1 if diff_only else 0,
            out_re, out_im,
        )
        return (out_re[:nt_v] + 1j * out_im[:nt_v]).copy()
    mode = 2 if (pde == "yukawa" and diff_only) else (1 if pde == "yukawa" else 0)
    bundle["dlp_3d_real"](
        xt_c, xs_c, nrm_c, ws_c,
        float(param), float(scale), mode, out_re,
    )
    return out_re[:nt_v] if cap_t == nt_v else out_re[:nt_v].copy()


def apply_dlp_3d_matvec_loopty(
    xt: np.ndarray,
    xs: np.ndarray,
    nrm: np.ndarray,
    ws: np.ndarray,
    sig: np.ndarray,
    pde: str,
    param: float,
    *,
    scale: float = 1.0,
) -> np.ndarray | None:
    """Apply matrix-free 3D DLP operator to ``sig`` of shape ``(ns, nrhs)``."""
    bundle = get_rcip_stage_bundle()
    if bundle is None or pde not in _PDE_CODE:
        return None
    sig_2d = np.atleast_2d(sig.T).T if sig.ndim == 1 else sig
    nt_v, ns_v, nr_v = len(xt), len(xs), sig_2d.shape[1]
    is_c = pde == "helmholtz" or np.iscomplexobj(sig_2d)
    dt = np.complex128 if is_c else np.float64
    if nt_v == 0 or ns_v == 0 or nr_v == 0:
        out0 = np.zeros((nt_v, nr_v), dtype=dt)
        return out0[:, 0] if sig.ndim == 1 else out0
    xt_c = as_f64(xt).reshape(nt_v, 3)
    xs_c = as_f64(xs).reshape(ns_v, 3)
    nrm_c = as_f64(nrm).reshape(ns_v, 3)
    ws_c = as_f64(ws).reshape(ns_v)
    out_re = np.zeros((nt_v, nr_v), dtype=np.float64)
    if pde == "helmholtz":
        out_im = np.zeros((nt_v, nr_v), dtype=np.float64)
        bundle["dlp_3d_mv_helm"](
            xt_c, xs_c, nrm_c, ws_c,
            as_f64(np.real(sig_2d)), as_f64(np.imag(sig_2d)),
            float(param), float(scale), out_re, out_im,
        )
        res = out_re + 1j * out_im
    else:
        iy = 1 if pde == "yukawa" else 0
        bundle["dlp_3d_mv_real"](
            xt_c, xs_c, nrm_c, ws_c, as_f64(np.real(sig_2d)),
            float(param), float(scale), iy, out_re,
        )
        if np.iscomplexobj(sig_2d):
            out_im = np.zeros((nt_v, nr_v), dtype=np.float64)
            bundle["dlp_3d_mv_real"](
                xt_c, xs_c, nrm_c, ws_c, as_f64(np.imag(sig_2d)),
                float(param), float(scale), iy, out_im,
            )
            res = out_re + 1j * out_im
        else:
            res = out_re
    return res[:, 0] if sig.ndim == 1 else res


def eval_bilinear_face_tsinh_3d_loopty(
    pos_t: np.ndarray,
    uq: np.ndarray,
    wuq: np.ndarray,
    lu: np.ndarray,
    vq: np.ndarray,
    wvq: np.ndarray,
    lv: np.ndarray,
    geom: np.ndarray,
    pde: str,
    param: float,
    *,
    scale: float = 1.0,
    diff_only: bool = False,
    is_flat: bool = False,
) -> np.ndarray | None:
    """Evaluate fused flat/bilinear 3D face tensor-product sinh close block."""
    bundle = get_rcip_stage_bundle()
    if bundle is None or pde not in _PDE_CODE:
        return None
    nt_v = len(pos_t)
    ou_v, ov_v = lu.shape[2], lv.shape[2]
    if nt_v == 0:
        dt = np.complex128 if pde == "helmholtz" else np.float64
        return np.zeros((0, ou_v * ov_v), dtype=dt)
    cap_t = _bucket_dim(nt_v, 4)
    pt_c = _pad_axis0(as_f64(pos_t).reshape(nt_v, 3), cap_t)
    geom_c = as_f64(geom).reshape(5, 3)
    uq_c = _pad_axis0(as_f64(uq), cap_t)
    wuq_c = _pad_axis0(as_f64(wuq), cap_t)
    lu_c = _pad_axis0(as_f64(lu), cap_t)
    vq_c = _pad_axis0(as_f64(vq), cap_t)
    wvq_c = _pad_axis0(as_f64(wvq), cap_t)
    lv_c = _pad_axis0(as_f64(lv), cap_t)
    out_re = np.empty((cap_t, ou_v, ov_v), dtype=np.float64)
    if pde == "helmholtz":
        out_im = np.empty((cap_t, ou_v, ov_v), dtype=np.float64)
        bundle["tsinh_3d_helm"](
            pt_c, uq_c, wuq_c, lu_c, vq_c, wvq_c, lv_c, geom_c,
            float(param), float(scale), 1 if diff_only else 0,
            out_re, out_im,
        )
        return (out_re[:nt_v] + 1j * out_im[:nt_v]).reshape(nt_v, ou_v * ov_v)
    mode = 2 if (pde == "yukawa" and diff_only) else (1 if pde == "yukawa" else 0)
    bundle["tsinh_3d_real"](
        pt_c, uq_c, wuq_c, lu_c, vq_c, wvq_c, lv_c, geom_c,
        float(param), float(scale), mode, 1 if is_flat else 0, out_re,
    )
    return out_re[:nt_v].reshape(nt_v, ou_v * ov_v).copy()


def closest_point_flat_quad_loopty(
    pos_t: np.ndarray,
    geom: np.ndarray,
    ua: float,
    ub: float,
    va: float,
    vb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute exact closest-point projection onto a flat 3D quad."""
    bundle = get_rcip_stage_bundle()
    if bundle is None:
        return None
    nt_v = len(pos_t)
    if nt_v == 0:
        z = np.empty(0, dtype=np.float64)
        return z, z.copy(), z.copy()
    cap_t = _bucket_dim(nt_v, 16)
    uc = np.empty(cap_t, dtype=np.float64)
    vc = np.empty(cap_t, dtype=np.float64)
    dist = np.empty(cap_t, dtype=np.float64)
    bundle["cp_flat_3d"](
        _pad_axis0(as_f64(pos_t).reshape(nt_v, 3), cap_t),
        as_f64(geom).reshape(5, 3),
        float(ua),
        float(ub),
        float(va),
        float(vb),
        uc,
        vc,
        dist,
    )
    if cap_t == nt_v:
        return uc, vc, dist
    return uc[:nt_v].copy(), vc[:nt_v].copy(), dist[:nt_v].copy()


def closest_point_bilinear_quad_loopty(
    pos_t: np.ndarray,
    geom: np.ndarray,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    *,
    n_iter: int = 6,
    refine_edges: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute closest-point projection onto a general bilinear 3D quad."""
    bundle = get_rcip_stage_bundle()
    if bundle is None:
        return None
    nt_v = len(pos_t)
    if nt_v == 0:
        z = np.empty(0, dtype=np.float64)
        z3 = np.empty((0, 3), dtype=np.float64)
        return z, z.copy(), z.copy(), z3, z3.copy()
    cap_t = _bucket_dim(nt_v, 8)
    uc = np.empty(cap_t, dtype=np.float64)
    vc = np.empty(cap_t, dtype=np.float64)
    dist = np.empty(cap_t, dtype=np.float64)
    ju = np.empty((cap_t, 3), dtype=np.float64)
    jv = np.empty((cap_t, 3), dtype=np.float64)
    bundle["cp_bilin_3d"](
        _pad_axis0(as_f64(pos_t).reshape(nt_v, 3), cap_t),
        as_f64(geom).reshape(5, 3),
        float(ua),
        float(ub),
        float(va),
        float(vb),
        int(n_iter),
        1 if refine_edges else 0,
        uc,
        vc,
        dist,
        ju,
        jv,
    )
    if cap_t == nt_v:
        return uc, vc, dist, ju, jv
    return (
        uc[:nt_v].copy(),
        vc[:nt_v].copy(),
        dist[:nt_v].copy(),
        ju[:nt_v].copy(),
        jv[:nt_v].copy(),
    )


def barycentric_lagrange_batch_loopty(
    src_nodes: np.ndarray, dst_nodes_2d: np.ndarray,
) -> np.ndarray | None:
    """Evaluate batched 1D barycentric Lagrange matrices via Loopty."""
    bundle = get_rcip_stage_bundle()
    if bundle is None:
        return None
    src_a = as_f64(src_nodes).ravel()
    dst_a = as_f64(dst_nodes_2d)
    p = len(src_a)
    nt_v, nq_v = dst_a.shape
    if nt_v == 0 or nq_v == 0:
        return np.empty((nt_v, nq_v, p), dtype=np.float64)
    a_v, b_v = float(np.min(src_a)), float(np.max(src_a))
    scale = 0.5 * (b_v - a_v) if b_v > a_v else 1.0
    mid = 0.5 * (a_v + b_v)
    src_s = as_f64((src_a - mid) / scale)
    diff = src_s[:, None] - src_s[None, :]
    np.fill_diagonal(diff, 1.0)
    bw = as_f64(1.0 / np.prod(diff, axis=1))
    cap_t = _bucket_dim(nt_v, 4)
    dst_p = _pad_axis0(dst_a, cap_t)
    out = np.empty((cap_t, nq_v, p), dtype=np.float64)
    bundle["bary_batch"](src_s, bw, mid, 1.0 / scale, dst_p, out)
    return out[:nt_v] if cap_t == nt_v else out[:nt_v].copy()


def eval_dlp_2d_laplace_loopty(
    xt: np.ndarray,
    xs: np.ndarray,
    nrm: np.ndarray,
    ws: np.ndarray | None = None,
    *,
    scale: float = 1.0,
) -> np.ndarray | None:
    """Evaluate weighted 2D Laplace DLP ``(nt, ns)`` matrix via Loopty."""
    bundle = get_rcip_stage_bundle()
    if bundle is None:
        return None
    nt_v, ns_v = len(xt), len(xs)
    if nt_v == 0 or ns_v == 0:
        return np.zeros((nt_v, ns_v), dtype=np.float64)
    cap_t, cap_s = _bucket_dim(nt_v, 16), _bucket_dim(ns_v, 16)
    ws_raw = np.ones(ns_v, dtype=np.float64) if ws is None else as_f64(ws).ravel()
    out = np.empty((cap_t, cap_s), dtype=np.float64)
    bundle["dlp_2d_lap"](
        _pad_axis0(as_f64(xt).reshape(nt_v, 2), cap_t),
        _pad_axis0(as_f64(xs).reshape(ns_v, 2), cap_s),
        _pad_axis0(as_f64(nrm).reshape(ns_v, 2), cap_s),
        _pad_axis0(ws_raw, cap_s),
        float(scale),
        out,
    )
    if cap_t == nt_v and cap_s == ns_v:
        return out
    return out[:nt_v, :ns_v].copy()


def accum_panel_2d_laplace_loopty(
    zt: np.ndarray,
    ct: np.ndarray,
    ot: np.ndarray,
    yz: np.ndarray,
    yc: np.ndarray,
    yoff: np.ndarray,
    ny: np.ndarray,
    wv: np.ndarray,
    *,
    is_dirichlet: bool,
    compute_grad: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None:
    """Accumulate 2D Laplace potential (and gradient) without dense blocks."""
    bundle = get_rcip_stage_bundle()
    if bundle is None:
        return None
    nt_v, ns_v = len(zt), len(yz)
    if nt_v * ns_v < 512:
        return None
    is_c = np.iscomplexobj(wv)
    dt = np.complex128 if is_c else np.float64
    if nt_v == 0 or ns_v == 0:
        z = np.zeros(nt_v, dtype=dt)
        return (z, z.copy(), z.copy()) if compute_grad else (z, None, None)
    cap_t, cap_s = _bucket_dim(nt_v, 16), _bucket_dim(ns_v, 32)
    stage = "panel_2d_dlp" if is_dirichlet else "panel_2d_slp"
    ztr = _pad_axis0(as_f64(zt.real), cap_t)
    zti = _pad_axis0(as_f64(zt.imag), cap_t)
    ct_c = _pad_axis0(as_i32(ct), cap_t, -1)
    otr = _pad_axis0(as_f64(ot.real), cap_t)
    oti = _pad_axis0(as_f64(ot.imag), cap_t)
    yzr = _pad_axis0(as_f64(yz.real), cap_s)
    yzi = _pad_axis0(as_f64(yz.imag), cap_s)
    yc_c = _pad_axis0(as_i32(yc), cap_s, -2)
    yor = _pad_axis0(as_f64(yoff.real), cap_s)
    yoi = _pad_axis0(as_f64(yoff.imag), cap_s)
    geom_args: tuple[Any, ...] = (
        ztr, zti, ct_c, otr, oti, yzr, yzi, yc_c, yor, yoi,
    )
    if is_dirichlet:
        geom_args = (
            *geom_args,
            _pad_axis0(as_f64(ny.real), cap_s),
            _pad_axis0(as_f64(ny.imag), cap_s),
        )
    cg_i = 1 if compute_grad else 0
    pot_r = np.zeros(cap_t, dtype=np.float64)
    gx_r = np.zeros(cap_t, dtype=np.float64)
    gy_r = np.zeros(cap_t, dtype=np.float64)
    bundle[stage](
        *geom_args, _pad_axis0(as_f64(np.real(wv)), cap_s),
        cg_i, pot_r, gx_r, gy_r,
    )
    if not is_c:
        if compute_grad:
            return pot_r[:nt_v].copy(), gx_r[:nt_v].copy(), gy_r[:nt_v].copy()
        return pot_r[:nt_v].copy(), None, None
    pot_i = np.zeros(cap_t, dtype=np.float64)
    gx_i = np.zeros(cap_t, dtype=np.float64)
    gy_i = np.zeros(cap_t, dtype=np.float64)
    bundle[stage](
        *geom_args, _pad_axis0(as_f64(np.imag(wv)), cap_s),
        cg_i, pot_i, gx_i, gy_i,
    )
    if compute_grad:
        return (
            pot_r[:nt_v] + 1j * pot_i[:nt_v],
            gx_r[:nt_v] + 1j * gx_i[:nt_v],
            gy_r[:nt_v] + 1j * gy_i[:nt_v],
        )
    return pot_r[:nt_v] + 1j * pot_i[:nt_v], None, None


def eval_far_dirichlet_diff_2d_loopty(
    dz: np.ndarray,
    d0: np.ndarray,
    y_tang: np.ndarray,
    wv: np.ndarray,
) -> np.ndarray | None:
    """Evaluate 2D Laplace far Dirichlet difference without dense blocks."""
    bundle = get_rcip_stage_bundle()
    if bundle is None:
        return None
    nt_v, ns_v = len(dz), len(d0)
    is_c = np.iscomplexobj(wv)
    dt = np.complex128 if is_c else np.float64
    if nt_v == 0 or ns_v == 0:
        return np.zeros(nt_v, dtype=dt)
    cap_t, cap_s = _bucket_dim(nt_v, 16), _bucket_dim(ns_v, 32)
    dzr = _pad_axis0(as_f64(dz.real), cap_t)
    dzi = _pad_axis0(as_f64(dz.imag), cap_t)
    d0r = _pad_axis0(as_f64(d0.real), cap_s, 1.0)
    d0i = _pad_axis0(as_f64(d0.imag), cap_s)
    ytr = _pad_axis0(as_f64(y_tang.real), cap_s)
    yti = _pad_axis0(as_f64(y_tang.imag), cap_s)
    out_r = np.zeros(cap_t, dtype=np.float64)
    bundle["far_dir_diff_2d"](
        dzr, dzi, d0r, d0i, ytr, yti,
        _pad_axis0(as_f64(np.real(wv)), cap_s), out_r,
    )
    if not is_c:
        return out_r[:nt_v].copy()
    out_i = np.zeros(cap_t, dtype=np.float64)
    bundle["far_dir_diff_2d"](
        dzr, dzi, d0r, d0i, ytr, yti,
        _pad_axis0(as_f64(np.imag(wv)), cap_s), out_i,
    )
    return out_r[:nt_v] + 1j * out_i[:nt_v]


def eval_dlp_axi_3d_loopty(
    rt: float,
    zt: float,
    rs: np.ndarray,
    zs: np.ndarray,
    nrs: np.ndarray,
    nzs: np.ndarray,
    js: np.ndarray,
    wu: np.ndarray,
    dphi: np.ndarray,
    wphi: np.ndarray,
    pde: str,
    param: float,
    *,
    scale: float = 1.0,
) -> np.ndarray | None:
    """Evaluate weighted 3D axisymmetric DLP ``(n_phi, n_u)`` via Loopty."""
    bundle = get_rcip_stage_bundle()
    if bundle is None or pde not in _PDE_CODE:
        return None
    np_v, nu_v = len(dphi), len(rs)
    if np_v == 0 or nu_v == 0:
        dt = np.complex128 if pde == "helmholtz" else np.float64
        return np.zeros((np_v, nu_v), dtype=dt)
    if np_v * nu_v < 1024:
        return None
    out_re = np.empty((np_v, nu_v), dtype=np.float64)
    args = (
        float(rt), float(zt),
        as_f64(rs).ravel(), as_f64(zs).ravel(),
        as_f64(nrs).ravel(), as_f64(nzs).ravel(),
        as_f64(js).ravel(), as_f64(wu).ravel(),
        as_f64(dphi).ravel(), as_f64(wphi).ravel(),
        float(param), float(scale),
    )
    if pde == "helmholtz":
        out_im = np.empty((np_v, nu_v), dtype=np.float64)
        bundle["dlp_axi_helm"](*args, out_re, out_im)
        return out_re + 1j * out_im
    iy = 1 if pde == "yukawa" else 0
    bundle["dlp_axi_real"](*args, iy, out_re)
    return out_re
