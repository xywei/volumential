# SPDX-License-Identifier: MIT
"""Unified batched 2D & 3D PDE recurrence P2M/L2P evaluators."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from loopty import Rows

from volumential.fmm.pde_recurrence import recurrences as _rec
from volumential.fmm.pde_recurrence.compiled_kernels import (
    _compile as _cmp,
    _tables as _tbl,
)
from volumential.fmm.pde_recurrence.recurrences import SolidHarmonicNormalization
from volumential.fmm.pde_recurrence.symmetry import PDESymmetryResult


_Arr = np.ndarray
_Ch = _tbl.ScatteredBoxChunks
_Dt = np.dtype[Any]
_Bk = _tbl.KernelBackend
_Norm = SolidHarmonicNormalization
_c = np.ascontiguousarray
_KW_ALIASES = (
    ("sources", "pts"), ("targets", "pts"),
    ("charges", "data"), ("locals_arr", "data"), ("q_chk", "data"),
)

def _bind_op(
    fn: Callable[..., _Arr], name: str, doc: str, *head: Any,
    param_kw: str | None = None, **tail: Any,
) -> Callable[..., _Arr]:
    """Bind fixed arguments onto a shared batched P2M/L2P driver."""
    def _w(*args: Any, **kwargs: Any) -> _Arr:
        """Execute bound batched PDE recurrence operator."""
        for old, new in _KW_ALIASES:
            if old in kwargs:
                kwargs[new] = kwargs.pop(old)
        if param_kw is not None and param_kw in kwargs:
            kwargs["param"] = kwargs.pop(param_kw)
        return fn(*head, *args, **tail, **kwargs)
    _w.__name__, _w.__qualname__, _w.__doc__ = name, name, doc
    return _w

def _resolve_ctx(
    pts: _Arr, starts: _Arr, ends: _Arr, bk: _Bk
) -> tuple[_Dt, int, Literal["loopty-c", "numpy"], _Arr, _Arr, int]:
    """Resolve dtype, SIMD width, backend, and CSR box bounds."""
    dt = np.dtype(np.asarray(pts).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    st, en = np.asarray(starts, np.int64), np.asarray(ends, np.int64)
    return (dt, _cmp._default_vec_w(dt), _cmp._resolve_backend(bk),
            st, en, int(st.shape[0]))

def _prep_3d_op(
    pts: _Arr, starts: _Arr, ends: _Arr, centers: _Arr, radii: _Arr, p: int,
    bk: _Bk, chunks: _Ch | None,
) -> tuple[_Dt, _Arr, _Arr, int, _Ch | None]:
    """Resolve 3D op context; return ``ch=None`` for NumPy fallback."""
    dt, vw, b, st, en, nb = _resolve_ctx(pts, starts, ends, bk)
    if b == "numpy" or p > _tbl.MAX_FUSED_BESSEL_ORDER:
        return dt, st, en, nb, None
    ch = chunks if chunks is not None else _tbl.pack_csr_box_chunks(
        st, en, centers, radii, pts, vec_w=vw, dtype=dt)
    return dt, st, en, nb, ch

@lru_cache(maxsize=64)
def _tables_3d_dt(p: int, dtype_str: str, norm: _Norm) -> tuple[_Arr, ...]:
    """Return contiguous 3D recurrence tables cast to *dtype_str*."""
    dt = np.dtype(dtype_str)
    a, b, w, ic, is_, sc, sb = _tbl._tables_3d_2d(p, norm)
    return _c(a, dt), _c(b, dt), _c(w, dt), ic, is_, _c(sc, dt), _c(sb, dt)

def _args_3d(
    ch: _Ch, p: int, dt: _Dt, norm: _Norm = "orthonormal_ball",
    w_ov: _Arr | None = None,
) -> dict[str, Any]:
    """Assemble shared 3D solid-harmonic kernel keyword arguments."""
    a, b, w, ic, is_, sc, sb = _tables_3d_dt(p, dt.str, norm)
    return {
        "px": ch.chunk_pts[0], "py": ch.chunk_pts[1], "pz": ch.chunk_pts[2],
        "cx": ch.centers[0], "cy": ch.centers[1], "cz": ch.centers[2],
        "inv_r": ch.inv_radii, "a_tab": a, "b_tab": b,
        "w_tab": w if w_ov is None else _c(w_ov, dt),
        "idx_c": ic, "idx_s": is_, "sec_c": sc, "sub_c": sb,
    }

def _apply_div_3d(mp3: _Arr, d_fwd: tuple[Any, ...]) -> _Arr:
    """Apply Cartesian 3D divergence stencil to 3 consecutive mode channels."""
    return (_cmp._apply_sparse_right(mp3[0], d_fwd[0])
            + _cmp._apply_sparse_right(mp3[1], d_fwd[1])
            + _cmp._apply_sparse_right(mp3[2], d_fwd[2]))

def _fill_grad_3d(
    dst: _Arr, off: int, c_mat: _Arr, d_adj: tuple[Any, ...], scale: Any = 1.0
) -> None:
    """Apply adjoint 3D gradient stencils into 3 consecutive channels of *dst*."""
    for j, d_t in enumerate(d_adj):
        dst[:, off + j, :] = _cmp._apply_sparse_right(c_mat, d_t) * scale

def _iter_boxes(
    starts: _Arr, ends: _Arr, centers: _Arr, radii: _Arr, pts: _Arr
) -> Iterator[tuple[int, int, int, _Arr, float]]:
    """Yield ``(b, s0, e0, pts_rel, r_b)`` for each non-empty CSR box."""
    nb, ctrs = int(starts.shape[0]), np.asarray(centers, np.float64)
    rad = np.broadcast_to(np.asarray(radii, np.float64), (nb,))
    pf = np.asarray(pts, np.float64)
    for b in range(nb):
        if (e0 := int(ends[b])) > (s0 := int(starts[b])):
            yield b, s0, e0, pf[s0:e0] - ctrs[b], float(rad[b])

def _dispatch_scalar(
    is_p2m: bool, starts: _Arr, ends: _Arr, centers: _Arr, radii: _Arr,
    pts: _Arr, data: _Arr, n_modes: int, backend: _Bk, chunks: _Ch | None,
    use_np: Callable[[Literal["loopty-c", "numpy"], _Arr], bool],
    eval_basis: Callable[[_Arr, float], _Arr],
    run_c: Callable[[_Ch, _Dt, _Arr, _Arr], _Arr],
) -> _Arr:
    """Shared scalar P2M/L2P dispatch across NumPy fallback and Loopty-C."""
    dt, vw, bk, st, en, nb = _resolve_ctx(pts, starts, ends, backend)
    rad = np.broadcast_to(np.asarray(radii, np.float64), (nb,))
    n_pts = int(np.asarray(pts).shape[0])
    if use_np(bk, rad):
        df = np.asarray(data, np.float64)
        out = np.zeros((nb, n_modes) if is_p2m else (n_pts,))
        for b, s0, e0, rel, rb in _iter_boxes(st, en, centers, radii, pts):
            phi = eval_basis(rel, rb)
            if is_p2m:
                out[b] = df[s0:e0] @ phi
            else:
                out[s0:e0] = phi @ df[b]
        return out.astype(dt, copy=False)
    ch = chunks if chunks is not None else _tbl.pack_csr_box_chunks(
        st, en, centers, radii, pts, vec_w=vw, dtype=dt)
    if ch.n_chunks == 0:
        return np.zeros((nb, n_modes) if is_p2m else n_pts, dtype=dt)
    val = _tbl._pack_point_values(ch, data, dt) if is_p2m else data
    res = run_c(ch, dt, rad, val)
    return res if is_p2m else _tbl._unpack_point_values(ch, res)

def _launch_harmonic(
    dim: int, ch: _Ch, p: int, dt: _Dt, *, is_p2m: bool, data: _Arr,
    w_n: _Arr | None = None, norm: _Norm = "orthonormal_ball",
    fn_in: _Arr | None = None, w_ov: _Arr | None = None,
    mp_out: _Arr | None = None,
) -> _Arr:
    """Launch compiled 2D/3D Laplace or Bessel-weighted ``P2M``/``L2P`` stage."""
    nm = 2 * p + 1 if dim == 2 else (p + 1) ** 2
    if ch.n_chunks == 0:
        return ((np.zeros((ch.n_boxes, nm), dt) if mp_out is None else mp_out)
                if is_p2m else np.empty((0, ch.vec_w), dt))
    wf = fn_in is not None
    if dim == 3:
        kw = _args_3d(ch, p, dt, norm, w_ov)
    else:
        assert w_n is not None
        ic, is_ = _tbl._idx_2d(p)
        kw = {"px": ch.chunk_pts[0], "py": ch.chunk_pts[1], "cx": ch.centers[0],
              "cy": ch.centers[1], "inv_r": ch.inv_radii, "w_n": _c(w_n, dt),
              "idx_c": ic, "idx_s": is_}
    if fn_in is not None:
        kw["fn_in"] = fn_in
    if is_p2m:
        out = np.zeros((ch.n_boxes, nm), dt) if mp_out is None else mp_out
        if dim == 3:
            (_cmp._compile_p2m_weighted_3d_c if wf
             else _cmp._compile_p2m_laplace_3d_c)(
                dt.str, ch.vec_w, _cmp._select_p2m_cap(p))(
                box_tiles=Rows(ch.box_tile_ids, offsets=ch.box_tile_offsets),
                tile_chunks=ch.tile_chunks, tile_valid=ch.tile_valid,
                q=_c(data, dt), mp=out, **kw)
        else:
            (_cmp._compile_p2m_weighted_2d_c if wf
             else _cmp._compile_p2m_laplace_2d_c)(dt.str, ch.vec_w)(
                box_chunks=Rows(ch.box_chunk_ids, offsets=ch.box_chunk_offsets),
                q=data, mp=out, **kw)
        return out
    pot = np.empty((ch.n_chunks, ch.vec_w), dt)
    ((_cmp._compile_l2p_weighted_3d_c if wf else _cmp._compile_l2p_laplace_3d_c)
     if dim == 3 else (_cmp._compile_l2p_weighted_2d_c if wf
                       else _cmp._compile_l2p_laplace_2d_c))(dt.str, ch.vec_w)(
        box_of_chunk=ch.box_of_chunk, loc=_c(data, dt), pot=pot, **kw)
    return pot

def _launch_l2p_3d_mrhs(ch: _Ch, loc_mrhs: _Arr, p: int, dt: _Dt) -> _Arr:
    """Launch multi-channel 3D Laplace ``L2P`` returning ``(n_ch, n_rhs, vw)``."""
    out = np.empty((ch.n_chunks, loc_mrhs.shape[1], ch.vec_w), dt)
    _cmp._compile_l2p_laplace_3d_mrhs_c(dt.str, ch.vec_w)(
        box_of_chunk=ch.box_of_chunk, loc=_c(loc_mrhs, dt), pot=out,
        **_args_3d(ch, p, dt))
    return out

def _miller_n_start_3d(order: int, max_z: float) -> int:
    """Compute conservative Miller downward start index for 3D Bessel."""
    return max(int(order) + 28,
               math.ceil(max_z + 4.5 * math.sqrt(max(max_z, 1.0)) + 28.0))

def _run_bessel_3d_on_chunks(
    is_p2m: bool, ch: _Ch, data: _Arr, order: int, param: float, *,
    kind: Literal["helmholtz", "yukawa"], dt: _Dt, r0: float,
    normalization: _Norm = "orthonormal_ball",
) -> _Arr:
    """Execute 2-stage compiled Miller Bessel + weighted 3D harmonic P2M/L2P."""
    p = int(order)
    if ch.n_chunks == 0:
        return (np.zeros((ch.n_boxes, (p + 1) ** 2), dt) if is_p2m
                else np.empty((0, ch.vec_w), dt))
    al = abs(float(param)) * r0
    w_ov = (None if normalization == "schmidt"
            else _tbl._bessel_3d_mode_weights(p, kind, _rec._quantize_param(al)))
    es = 0.0 if (normalization == "schmidt" or kind != "yukawa") else al
    fn_buf = np.empty((ch.n_chunks, p + 1, ch.vec_w), dt)
    _cmp._compile_miller_bessel_3d_c(dt.str, ch.vec_w, int(kind == "yukawa"))(
        n_miller=np.int32(_miller_n_start_3d(p, al * 1.2)),
        param=dt.type(abs(float(param))), exp_shift=dt.type(es),
        box_of_chunk=ch.box_of_chunk, px=ch.chunk_pts[0], py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2], cx=ch.centers[0], cy=ch.centers[1], cz=ch.centers[2],
        fn_out=fn_buf)
    return _launch_harmonic(
        3, ch, p, dt, is_p2m=is_p2m, data=data, norm=normalization,
        fn_in=fn_buf, w_ov=w_ov)

_run_bessel_3d_p2m_on_chunks = _bind_op(
    _run_bessel_3d_on_chunks, "_run_bessel_3d_p2m_on_chunks", "3D Bessel P2M.", True)
_run_bessel_3d_l2p_on_chunks = _bind_op(
    _run_bessel_3d_on_chunks, "_run_bessel_3d_l2p_on_chunks", "3D Bessel L2P.",
    False)

def _eval_bessel_3d_schmidt(
    pts_rel: _Arr, order: int, param: float, radius: float, kind: str,
) -> _Arr:
    """Evaluate Schmidt-normalized 3D spherical Bessel harmonics at *pts_rel*."""
    phi = np.array(
        _rec.eval_laplace_3d(pts_rel, order, radius=radius, normalization="schmidt"),
        dtype=np.float64, copy=True)
    fn_fn = (_rec.reduced_spherical_bessel_j if kind == "helmholtz"
             else _rec.reduced_spherical_bessel_i)
    fn = fn_fn(order, abs(float(param)) * np.linalg.norm(pts_rel, axis=1))
    return phi * fn[:, _rec._mode_degrees(3, int(order))]

def _nh_2d(p: int, param: float, rad: _Arr) -> tuple[float, int]:
    """Compute 2D scaled wavenumber and Miller half-start index."""
    al = abs(float(param)) * (float(rad[0]) if rad.size else 1.0)
    ns = max(p + 32, math.ceil(al * 1.2 + 4.5 * math.sqrt(max(al, 1.0)) + 32))
    return al, (ns + 1) // 2

def _run_scalar_c(
    dim: int, is_p2m: bool, p: int, param: float,
    kind: Literal["laplace", "helmholtz", "yukawa"], norm: _Norm,
    ch: _Ch, dt: _Dt, rad: _Arr, val: _Arr,
) -> _Arr:
    """Run compiled 2D or 3D scalar harmonic/Bessel kernel on packed *ch*."""
    if dim == 3:
        if kind == "laplace":
            return _launch_harmonic(3, ch, p, dt, is_p2m=is_p2m, data=val, norm=norm)
        return _run_bessel_3d_on_chunks(
            is_p2m, ch, val, p, param, kind=kind, dt=dt,
            r0=float(np.max(rad)) if rad.size else 1.0, normalization=norm)
    fn_buf: _Arr | None = None
    if kind == "laplace":
        w_n = _rec._laplace_2d_weights(p)[_tbl._idx_2d(p)[0]]
    else:
        al, nh = _nh_2d(p, param, rad)
        fn_buf = np.empty((ch.n_chunks, p + 1, ch.vec_w), dt)
        _cmp._compile_miller_bessel_2d_c(dt.str, ch.vec_w)(
            n_half=np.int32(nh), k_val=dt.type(abs(float(param))),
            box_of_chunk=ch.box_of_chunk, px=ch.chunk_pts[0], py=ch.chunk_pts[1],
            cx=ch.centers[0], cy=ch.centers[1], fn_out=fn_buf)
        w_n = _tbl._bessel_2d_mode_weights(p, "helmholtz", _rec._quantize_param(al))
    return _launch_harmonic(
        2, ch, p, dt, is_p2m=is_p2m, data=val, w_n=w_n, fn_in=fn_buf)

def _scalar_eval(
    dim: int, is_p2m: bool, box_starts: _Arr, box_ends: _Arr, centers: _Arr,
    radii: _Arr, pts: _Arr, data: _Arr, order: int, param: float = 0.0, *,
    kind: Literal["laplace", "helmholtz", "yukawa"] = "laplace",
    normalization: _Norm = "orthonormal_ball", backend: _Bk = "auto",
    chunks: _Ch | None = None,
) -> _Arr:
    """Unified batched 2D & 3D Laplace / Helmholtz / Yukawa P2M & L2P."""
    p, is_lap = int(order), kind == "laplace"
    if dim == 3 and normalization not in ("orthonormal_ball", "schmidt"):
        raise ValueError(f"Unknown normalization {normalization!r}")
    nm = 2 * p + 1 if dim == 2 else (p + 1) ** 2
    return _dispatch_scalar(
        is_p2m, box_starts, box_ends, centers, radii, pts, data, nm, backend, chunks,
        lambda bk, rad: (
            bk == "numpy" or p > _tbl.MAX_FUSED_BESSEL_ORDER
            or (not is_lap and (dim == 2 or normalization != "schmidt")
                and not _tbl._is_uniform_radius(rad))
            or (dim == 2 and not is_lap and _nh_2d(p, param, rad)[1] >= 95)),
        lambda x, r: np.asarray(
            (_rec.eval_laplace_3d(x, p, radius=r, normalization="schmidt")
             if kind == "laplace"
             else _eval_bessel_3d_schmidt(x, p, param, r, kind))
            if (dim == 3 and normalization == "schmidt")
            else _rec._eval_scalar_iso(kind, dim, x, p, param, radius=r)),
        lambda ch, dt, rad, val: _run_scalar_c(
            dim, is_p2m, p, param, kind, normalization, ch, dt, rad, val))

def _bs(
    name: str, dim: int, is_p2m: bool, kind: str | None = None,
    pkw: str | None = None,
) -> Callable[..., _Arr]:
    """Bind a named batched scalar P2M/L2P operator onto ``_scalar_eval``."""
    tail: dict[str, Any] = {} if kind is None else {"kind": kind}
    if kind == "laplace":
        tail["param"] = 0.0
    doc = f"{dim}D {kind or 'Bessel'} {'P2M' if is_p2m else 'L2P'}."
    return _bind_op(
        _scalar_eval, name, doc, dim, is_p2m, param_kw=pkw, **tail)

p2m_laplace_2d = _bs("p2m_laplace_2d", 2, True, "laplace")
l2p_laplace_2d = _bs("l2p_laplace_2d", 2, False, "laplace")
p2m_helmholtz_2d = _bs("p2m_helmholtz_2d", 2, True, "helmholtz", "k")
l2p_helmholtz_2d = _bs("l2p_helmholtz_2d", 2, False, "helmholtz", "k")
p2m_laplace_3d = _bs("p2m_laplace_3d", 3, True, "laplace")
l2p_laplace_3d = _bs("l2p_laplace_3d", 3, False, "laplace")
_p2m_bessel_3d_impl = _bs("_p2m_bessel_3d_impl", 3, True)
_l2p_bessel_3d_impl = _bs("_l2p_bessel_3d_impl", 3, False)
p2m_helmholtz_3d = _bs("p2m_helmholtz_3d", 3, True, "helmholtz", "k")
l2p_helmholtz_3d = _bs("l2p_helmholtz_3d", 3, False, "helmholtz", "k")
p2m_yukawa_3d = _bs("p2m_yukawa_3d", 3, True, "yukawa", "kappa")
l2p_yukawa_3d = _bs("l2p_yukawa_3d", 3, False, "yukawa", "kappa")

def l2p_laplace_grad_3d(
    box_starts: _Arr, box_ends: _Arr, centers: _Arr, radii: _Arr, targets: _Arr,
    locals_arr: _Arr, order: int, *, backend: _Bk = "auto",
    chunks: _Ch | None = None,
) -> tuple[_Arr, _Arr]:
    """Batched 3D Laplace ``L2P`` returning ``(pot (N,), grad (N, 3))``."""
    p, n_pts = int(order), int(np.asarray(targets).shape[0])
    dt, st, en, _, ch = _prep_3d_op(
        targets, box_starts, box_ends, centers, radii, p, backend, chunks)
    if ch is None:
        loc, pot, grad = (np.asarray(locals_arr, np.float64),
                          np.zeros(n_pts), np.zeros((n_pts, 3)))
        for b, s0, e0, rel, rb in _iter_boxes(st, en, centers, radii, targets):
            phi, gphi = _rec.eval_laplace_3d(rel, p, radius=rb, return_grad=True)
            assert isinstance(phi, _Arr) and isinstance(gphi, _Arr)
            pot[s0:e0], grad[s0:e0] = phi @ loc[b], np.einsum(
                "nmj,m->nj", gphi, loc[b])
        return pot.astype(dt, copy=False), grad.astype(dt, copy=False)
    if ch.n_chunks == 0:
        return np.zeros(n_pts, dt), np.zeros((n_pts, 3), dt)
    loc_f = np.asarray(locals_arr, np.float64)
    loc_4 = np.empty((ch.n_boxes, 4, loc_f.shape[1]), dt)
    loc_4[:, 0, :] = loc_f
    _fill_grad_3d(loc_4, 1, loc_f, _tbl._laplace_3d_orthonormal_diff_ops(p)[3:],
                  ch.inv_radii.astype(np.float64)[:, None])
    oc = _launch_l2p_3d_mrhs(ch, loc_4, p, dt)
    grad = np.column_stack(
        [_tbl._unpack_point_values(ch, oc[:, j, :]) for j in (1, 2, 3)])
    return _tbl._unpack_point_values(ch, oc[:, 0, :]), _c(grad, dt)

def p2m_laplace_dipole_3d(
    box_starts: _Arr, box_ends: _Arr, centers: _Arr, radii: _Arr, sources: _Arr,
    dipoles: _Arr, order: int, *, backend: _Bk = "auto", chunks: _Ch | None = None,
) -> _Arr:
    """Batched 3D Laplace dipole/double-layer ``P2M``."""
    p, nm = int(order), (int(order) + 1) ** 2
    dt, st, en, nb, ch = _prep_3d_op(
        sources, box_starts, box_ends, centers, radii, p, backend, chunks)
    dip = np.asarray(dipoles, dtype=dt)
    if dip.ndim != 2 or dip.shape[1] != 3:
        raise ValueError(f"dipoles must have shape (N, 3), got {dip.shape}")
    if ch is None:
        dip_f, mp = dip.astype(np.float64), np.zeros((nb, nm))
        for b, s0, e0, rel, rb in _iter_boxes(st, en, centers, radii, sources):
            _, gphi = _rec.eval_laplace_3d(rel, p, radius=rb, return_grad=True)
            assert isinstance(gphi, _Arr)
            mp[b] = np.einsum("nj,nmj->m", dip_f[s0:e0], gphi)
        return mp.astype(dt, copy=False)
    if ch.n_chunks == 0:
        return np.zeros((nb, nm), dt)
    mp_3 = np.empty((3, ch.n_boxes, nm), dt)
    for j in range(3):
        _launch_harmonic(
            3, ch, p, dt, is_p2m=True,
            data=_tbl._pack_point_values(ch, dip[:, j], dt), mp_out=mp_3[j])
    return _c(_apply_div_3d(mp_3.astype(np.float64),
                            _tbl._laplace_3d_orthonormal_diff_ops(p)[:3])
              * ch.inv_radii.astype(np.float64)[:, None], dt)

def _transform_chunks_anisotropic_3d(
    ch: _Ch, sym: PDESymmetryResult, dt: _Dt
) -> tuple[_Ch, _Arr, float]:
    """Apply compiled 3D affine-gauge kernel to *ch*."""
    l_inv = np.eye(3) if sym.affine_matrix is None else np.linalg.inv(
        sym.affine_matrix)
    b_t = (np.zeros(3) if sym.drift_vector is None
           else np.asarray(sym.drift_vector, np.float64))
    op_n = float(np.linalg.norm(l_inv, ord=2))
    xt, yt, zt, gauge = (np.empty((ch.n_chunks, ch.vec_w), dt) for _ in range(4))
    _cmp._compile_affine_gauge_3d_c(dt.str, ch.vec_w)(
        l_inv=_c(l_inv, dt), b_tilde=_c(b_t, dt), box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0], py=ch.chunk_pts[1], pz=ch.chunk_pts[2],
        cx=ch.centers[0], cy=ch.centers[1], cz=ch.centers[2],
        xt_out=xt, yt_out=yt, zt_out=zt, gauge_out=gauge)
    zc = np.zeros(ch.n_boxes, dt)
    return _tbl.ScatteredBoxChunks(
        3, ch.vec_w, ch.n_boxes, ch.n_pts, ch.n_chunks, ch.box_chunk_offsets,
        ch.box_chunk_ids, ch.box_of_chunk, (xt, yt, zt), (zc, zc, zc),
        _c(ch.inv_radii / dt.type(op_n), dt), _c(ch.radii * dt.type(op_n), dt),
        ch.point_to_chunk_slot, ch.is_aligned, ch.box_tile_offsets,
        ch.box_tile_ids, ch.tile_chunks, ch.tile_valid), gauge, op_n

def _run_aniso_3d_c(
    is_p2m: bool, p: int, sym: PDESymmetryResult, ch: _Ch, dt: _Dt,
    rad: _Arr, val: _Arr,
) -> _Arr:
    """Run compiled 3D affine-gauge + harmonic/Bessel P2M or L2P."""
    ch_t, gauge, op_n = _transform_chunks_anisotropic_3d(ch, sym, dt)
    arg = _c(val * gauge, dt) if is_p2m else val
    if sym.family == "laplace":
        res = _launch_harmonic(3, ch_t, p, dt, is_p2m=is_p2m, data=arg)
    else:
        kind: Literal["helmholtz", "yukawa"] = (
            "helmholtz" if sym.family == "helmholtz" else "yukawa")
        prm = (sym.k or 0.0) if kind == "helmholtz" else (sym.kappa or 0.0)
        res = _run_bessel_3d_on_chunks(
            is_p2m, ch_t, arg, p, prm, kind=kind, dt=dt, r0=float(rad[0]) * op_n)
    return res if is_p2m else res * gauge

def _anisotropic_3d_eval(
    is_p2m: bool, box_starts: _Arr, box_ends: _Arr, centers: _Arr, radii: _Arr,
    pts: _Arr, data: _Arr, order: int, sym: PDESymmetryResult, *,
    backend: _Bk = "auto", chunks: _Ch | None = None,
) -> _Arr:
    """Shared batched 3D anisotropic elliptic ``P2M`` / ``L2P`` driver."""
    if sym.dim != 3 or sym.family not in ("laplace", "helmholtz", "yukawa"):
        raise ValueError(f"Anisotropic 3D requires 3D 2nd-order scalar, got {sym!r}")
    p = int(order)
    return _dispatch_scalar(
        is_p2m, box_starts, box_ends, centers, radii, pts, data, (p + 1) ** 2,
        backend, chunks,
        lambda bk, rad: (bk == "numpy" or not _tbl._is_uniform_radius(rad)
                         or p > _tbl.MAX_FUSED_BESSEL_ORDER),
        lambda x, r: np.asarray(_rec.eval_anisotropic_elliptic(x, p, sym, radius=r)),
        lambda ch, dt, rad, val: _run_aniso_3d_c(is_p2m, p, sym, ch, dt, rad, val))

p2m_anisotropic_3d = _bind_op(
    _anisotropic_3d_eval, "p2m_anisotropic_3d", "3D anisotropic P2M.", True)
l2p_anisotropic_3d = _bind_op(
    _anisotropic_3d_eval, "l2p_anisotropic_3d", "3D anisotropic L2P.", False)

def stokes_3d_mode_slices(order: int) -> tuple[int, int, int, int]:
    """Return ``(n_irrot, n_tor, n_p0, n_pol)`` matching ``eval_stokes_3d``."""
    p = int(order)
    return ((p + 2) ** 2 - 1, ((p + 1) ** 2 - 1) if p >= 1 else 0,
            1, (p * p - 1) if p >= 2 else 0)

def _chunk_rel_coords(ch: _Ch) -> tuple[_Arr, _Arr, _Arr, _Arr]:
    """Return chunk-relative ``(dx, dy, dz, r2)`` arrays."""
    dx, dy, dz = (
        ch.chunk_pts[j] - ch.centers[j][ch.box_of_chunk][:, None] for j in range(3))
    return dx, dy, dz, dx * dx + dy * dy + dz * dz

def _stokes_pol_iter(
    p: int, off: int
) -> Iterator[tuple[slice, slice, float, float]]:
    """Yield ``(sh, so, alpha_n, beta_n)`` for Lamb poloidal degrees ``1..p-1``."""
    for n in range(1, p):
        yield (slice(n * n, (n + 1) ** 2),
               slice(off + n * n - 1, off + (n + 1) ** 2 - 1),
               (n + 3) / (2 * (n + 1) * (2 * n + 3)),
               -n / ((n + 1) * (2 * n + 3)))

def p2m_stokes_3d(
    box_starts: _Arr, box_ends: _Arr, centers: _Arr, radii: _Arr, sources: _Arr,
    forces: _Arr, order: int, *, pressure_weights: _Arr | None = None,
    viscosity: float = 1.0, backend: _Bk = "auto", chunks: _Ch | None = None,
) -> _Arr:
    """Batched 3D Stokes Lamb :math:`O(p^2)` scattered ``P2M``."""
    p, mu = int(order), float(viscosity)
    n_irr, n_tor, _, n_pol = stokes_3d_mode_slices(p)
    n_st = n_irr + n_tor + 1 + n_pol
    dt, st, en, nb, ch = _prep_3d_op(
        sources, box_starts, box_ends, centers, radii, p, backend, chunks)
    f_arr = np.asarray(forces, dtype=dt)
    if f_arr.ndim != 2 or f_arr.shape[1] != 3:
        raise ValueError(f"forces must have shape (N, 3), got {f_arr.shape}")
    pw = (np.zeros(f_arr.shape[0], dt) if pressure_weights is None
          else np.asarray(pressure_weights, dt))
    if ch is None:
        ff, pw_f, mp = f_arr.astype(np.float64), pw.astype(np.float64), np.zeros(
            (nb, n_st))
        for b, s0, e0, rel, rb in _iter_boxes(st, en, centers, radii, sources):
            ev = _rec.eval_stokes_3d(rel, p, viscosity=mu, radius=rb)
            mp[b] = (np.einsum("nj,nmj->m", ff[s0:e0], ev.velocity)
                     + pw_f[s0:e0] @ ev.pressure)
        return mp.astype(dt, copy=False)
    if ch.n_chunks == 0:
        return np.zeros((nb, n_st), dt)
    fx, fy, fz = (_tbl._pack_point_values(ch, f_arr[:, j], dt) for j in range(3))
    dx, dy, dz, r2 = _chunk_rel_coords(ch)
    q_ch = (fx, fy, fz, fy * dz - fz * dy, fz * dx - fx * dz, fx * dy - fy * dx,
            r2 * fx, r2 * fy, r2 * fz, fx * dx + fy * dy + fz * dz,
            _tbl._pack_point_values(ch, pw, dt))
    p_hi = p + 1
    mp_11 = np.empty((11, ch.n_boxes, (p_hi + 1) ** 2), dt)
    for j, q_j in enumerate(q_ch):
        _launch_harmonic(3, ch, p_hi, dt, is_p2m=True, data=q_j, mp_out=mp_11[j])
    d_fwd = _tbl._laplace_3d_orthonormal_diff_ops(p_hi)[:3]
    mp_f, inv_r = mp_11.astype(np.float64), ch.inv_radii.astype(np.float64)[:, None]
    out, off = np.zeros((ch.n_boxes, n_st)), n_irr
    out[:, :n_irr] = _apply_div_3d(mp_f[0:3], d_fwd)[:, 1 : 1 + n_irr]
    if n_tor > 0:
        out[:, off : off + n_tor] = (
            _apply_div_3d(mp_f[3:6], d_fwd) * inv_r)[:, 1 : 1 + n_tor]
        off += n_tor
    out[:, off], off = mu * mp_f[10, :, 0], off + 1
    if n_pol > 0:
        g_r2f = _apply_div_3d(mp_f[6:9], d_fwd) * inv_r
        for sh, so, al, be in _stokes_pol_iter(p, off):
            out[:, so] = (al * g_r2f[:, sh] + be * mp_f[9][:, sh]
                          + mu * mp_f[10][:, sh]) * inv_r
    return _c(out, dt)

def l2p_stokes_3d(
    box_starts: _Arr, box_ends: _Arr, centers: _Arr, radii: _Arr, targets: _Arr,
    locals_arr: _Arr, order: int, *, viscosity: float = 1.0,
    backend: _Bk = "auto", chunks: _Ch | None = None,
) -> tuple[_Arr, _Arr]:
    """Batched 3D Stokes Lamb :math:`O(p^2)` scattered ``L2P``."""
    p, mu, n_pts = int(order), float(viscosity), int(np.asarray(targets).shape[0])
    n_irr, n_tor, n_p0, n_pol = stokes_3d_mode_slices(p)
    dt, st, en, _, ch = _prep_3d_op(
        targets, box_starts, box_ends, centers, radii, p, backend, chunks)
    if ch is None:
        loc, vel, pres = (np.asarray(locals_arr, np.float64),
                          np.zeros((n_pts, 3)), np.zeros(n_pts))
        for b, s0, e0, rel, rb in _iter_boxes(st, en, centers, radii, targets):
            ev = _rec.eval_stokes_3d(rel, p, viscosity=mu, radius=rb)
            vel[s0:e0] = np.einsum("nmj,m->nj", ev.velocity, loc[b])
            pres[s0:e0] = ev.pressure @ loc[b]
        return vel.astype(dt, copy=False), pres.astype(dt, copy=False)
    if ch.n_chunks == 0:
        return np.zeros((n_pts, 3), dt), np.zeros(n_pts, dt)
    p_hi, n_hi = p + 1, (p + 2) ** 2
    d_adj = _tbl._laplace_3d_orthonormal_diff_ops(p_hi)[3:]
    loc_f, inv_r = (np.asarray(locals_arr, np.float64),
                    ch.inv_radii.astype(np.float64)[:, None])
    loc_11, off, c_buf = (np.zeros((ch.n_boxes, 11, n_hi)), n_irr,
                          np.zeros((ch.n_boxes, n_hi)))
    c_buf[:, 1 : 1 + n_irr] = loc_f[:, :n_irr]
    _fill_grad_3d(loc_11, 0, c_buf, d_adj)
    if n_tor > 0:
        c_buf.fill(0.0)
        c_buf[:, 1 : 1 + n_tor] = loc_f[:, off : off + n_tor]
        _fill_grad_3d(loc_11, 3, c_buf, d_adj, inv_r)
        off += n_tor
    loc_11[:, 10, 0], off = mu * loc_f[:, off], off + n_p0
    if n_pol > 0:
        c_buf.fill(0.0)
        for sh, so, al, be in _stokes_pol_iter(p, off):
            cp_n = loc_f[:, so] * inv_r
            c_buf[:, sh], loc_11[:, 9, sh] = al * cp_n, be * cp_n
            loc_11[:, 10, sh] = mu * cp_n
        _fill_grad_3d(loc_11, 6, c_buf, d_adj, inv_r)
    oc = _launch_l2p_3d_mrhs(ch, loc_11, p_hi, dt)
    dx, dy, dz, r2 = _chunk_rel_coords(ch)
    u_xyz = (
        oc[:, 0] + dy * oc[:, 5] - dz * oc[:, 4] + r2 * oc[:, 6] + dx * oc[:, 9],
        oc[:, 1] + dz * oc[:, 3] - dx * oc[:, 5] + r2 * oc[:, 7] + dy * oc[:, 9],
        oc[:, 2] + dx * oc[:, 4] - dy * oc[:, 3] + r2 * oc[:, 8] + dz * oc[:, 9])
    vel = np.column_stack([_tbl._unpack_point_values(ch, c) for c in u_xyz])
    return _c(vel, dt), _c(_tbl._unpack_point_values(ch, oc[:, 10, :]), dt)
