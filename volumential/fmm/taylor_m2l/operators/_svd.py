# SPDX-License-Identifier: MIT
"""Universal parity-preserving SVD/ID 6-cone M2L operators and metrics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import make_dataclass, replace
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l import basis as _tb
from volumential.fmm.taylor_m2l.operators import _monomial as _mo, _quadrature as _tq


_SVD_CACHE: dict[tuple[Any, ...], Any] = {}

class SVDConePairOps(make_dataclass("_SVDPairBase", [
    ("rank", int),
    *((n, np.ndarray) for n in (
        "u_mat", "v_mat", "c_quad",
        "u_sgn_x", "u_sgn_y", "u_sgn_z", "v_sgn_x", "v_sgn_y", "v_sgn_z",
    )),
    ("max_rel_err", float),
], frozen=True)):
    """Compressed SVD operators for one axis pair (``±z``, ``±y``, or ``±x``)."""

class SVDOperators(make_dataclass("_SVDOpsBase", [
    ("basis", Any), ("parsed", Any), ("tol", float), ("is_complex", bool),
    ("cone_pair_ops", tuple[SVDConePairOps, ...]),
    *((n, np.ndarray) for n in _mo._SWAP_ATTRS),
    ("quad_offsets", np.ndarray),
    ("dim", int, 3), ("full_signed_cones", bool, False),
], frozen=True)):
    """Complete :math:`2d`-cone SVD-compressed M2L operator bundle."""

    @property
    def rank(self) -> int:
        """Primary-cone compressed rank :math:`r(\\varepsilon)`."""
        return self.cone_pair_ops[0].rank
    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of stored SVD tables (unique cone pairs + swaps)."""
        tot = sum(getattr(self, n).nbytes for n in _mo._SWAP_ATTRS)
        seen: list[SVDConePairOps] = []
        for cp in self.cone_pair_ops:
            if not any(cp is prev for prev in seen):
                seen.append(cp)
                tot += cp.u_mat.nbytes + cp.v_mat.nbytes + cp.c_quad.nbytes
        return int(tot)

def _gl_volume_grid(dim: int, q: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = leggauss(q)
    u1, w1 = 0.5 * t, 0.5 * w
    if dim == 1:
        return np.ascontiguousarray(u1[:, None], float), w1
    pts = np.column_stack(
        [g.ravel() for g in np.meshgrid(*([u1] * dim), indexing="ij")]
    )
    wall = np.prod(np.meshgrid(*([w1] * dim), indexing="ij"), axis=0).ravel()
    return np.ascontiguousarray(pts, float), wall

def _canonical_quadrant_offsets(dim: int = 3) -> np.ndarray:
    d = int(dim)
    rows = (
        [[2], [3]] if d == 1 else (
            [[u, z] for z in (2, 3) for u in range(4)] if d == 2 else
            [[u, v, z] for z in (2, 3) for u in range(4) for v in range(4)]
        )
    )
    return np.ascontiguousarray(rows, np.int32)

def _qr_svd_left(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rm = np.asarray(np.linalg.qr(mat.conj().T, mode="r"))
    u, s, _ = np.linalg.svd(rm.conj().T, full_matrices=False)
    return u, s

def _finalize_cone_pair(
    t_arr: np.ndarray, u_m: np.ndarray, v_m: np.ndarray,
    signs: tuple[np.ndarray, ...],
) -> SVDConePairOps:
    dt = np.complex128 if np.iscomplexobj(t_arr) else float
    cq = np.ascontiguousarray(u_m.conj().T[None] @ t_arr @ v_m[None], dt)
    tr = u_m[None] @ cq @ v_m.conj().T[None]
    err = float(np.max(
        np.linalg.norm(t_arr - tr, axis=(1, 2))
        / np.maximum(np.linalg.norm(t_arr, axis=(1, 2)), 1e-300)
    ))
    _tb._freeze(u_m, v_m, cq, *signs)
    return SVDConePairOps(int(u_m.shape[1]), u_m, v_m, cq, *signs, err)

def _compress_cone_pair_svd(
    t_quad: np.ndarray, basis: Any, tol: float, *, blocked: bool = True
) -> SVDConePairOps:
    _, nm, _ = t_quad.shape
    dt = np.complex128 if np.iscomplexobj(t_quad) else float
    d = basis.dim if blocked else 0
    pgs = (
        [np.flatnonzero(basis.parities == p) for p in range(1 << d)]
        if blocked else [np.arange(nm, dtype=np.int32)]
    )
    sul, svl = [], []
    for p, idx in enumerate(pgs):
        if idx.size:
            sul.append((p, *_qr_svd_left(
                t_quad[:, idx, :].transpose(1, 0, 2).reshape(idx.size, -1)
            )))
            svl.append((p, *_qr_svd_left(
                t_quad[:, :, idx].transpose(2, 0, 1).reshape(idx.size, -1).conj()
            )))

    def _col(blks: list[Any]) -> tuple[np.ndarray, list[int]]:
        sm = max((float(s[0]) for _, _, s in blks if s.size), default=0.0)
        thr, cols, pars = 0.025 * float(tol) * max(sm, 1e-300), [], []
        for p, qp, sp_ in blks:
            if (rp := int(np.sum(sp_ > thr)) or (1 if p == 0 and sp_.size else 0)):
                b = np.zeros((nm, rp), dt)
                b[pgs[p], :] = qp[:, :rp]
                cols.append(b)
                pars.extend([p] * rp)
        return np.ascontiguousarray(np.hstack(cols), dt), pars

    (um, upa), (vm, vpa) = _col(sul), _col(svl)
    rk = max(int(um.shape[1]), int(vm.shape[1]))
    padded = []
    for m0, ps in ((um, upa), (vm, vpa)):
        if (pad := rk - int(m0.shape[1])) > 0:
            ps.extend([0] * pad)
            m1 = np.ascontiguousarray(np.hstack([m0, np.zeros((nm, pad), dt)]))
        else:
            m1 = m0
        padded.append((m1, np.asarray(ps, np.int32)))
    (um, ua), (vm, va) = padded
    bits = ((0, 0, 0), (0, 0, 1), (1, 0, 2), (1, 2, 4))[d]
    sg = tuple(
        np.ones(rk) if b == 0 else np.where((a & b) != 0, -1.0, 1.0)
        for a in (ua, va) for b in bits
    )
    return _finalize_cone_pair(t_quad, um, vm, sg)

def _two_shell_face_nodes(dim: int, m_out: int, m_in: int) -> np.ndarray:
    pts: list[np.ndarray] = []
    for ms, rad in ((m_out, 0.5), (m_in, 0.31)):
        if ms <= 0:
            continue
        u = rad * leggauss(ms)[0]
        if dim == 2:
            for s in (-rad, rad):
                fs = np.full(ms, s)
                pts.extend((np.column_stack([fs, u]), np.column_stack([u, fs])))
        else:
            g1, g2 = (g.ravel() for g in np.meshgrid(u, u, indexing="ij"))
            for ax in range(3):
                for s in (-rad, rad):
                    cs = [g1, g2]
                    cs.insert(ax, np.full(g1.size, s))
                    pts.append(np.column_stack(cs))
    return np.ascontiguousarray(np.vstack(pts), float)

def _two_shell_collocation_pinv(
    dim: int, order: int, pde_order: int, n_modes: int,
    eval_fn: Callable[[np.ndarray], np.ndarray],
    volume_fn: Callable[[], tuple[np.ndarray, np.ndarray]], *,
    m_out_2d: int, svd_tol: float, is_complex: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if dim == 1 or pde_order not in (2, 4):
        return volume_fn()
    mo = m_out_2d if dim == 2 else max((2 * order) // 3 + 3, 6)
    mi = max(order // 2 + 3, 5) if (dim == 2 or pde_order == 4) else max(
        order // 3 + 3, 4
    )
    if (pts := _two_shell_face_nodes(dim, mo, mi)).shape[0] < n_modes:
        return volume_fn()
    us, ss, vhs = np.linalg.svd(eval_fn(pts), full_matrices=False)
    if ss.size < n_modes or float(ss[-1]) < svd_tol * max(float(ss[0]), 1e-300):
        return volume_fn()
    dt = np.complex128 if is_complex else float
    vp = np.ascontiguousarray((vhs.conj().T / ss[None]) @ us.conj().T, dt)
    _tb._freeze(pts, vp)
    return pts, vp

def _collocation_m2l_matrices(
    parsed: Any, pts_t: np.ndarray, vp_t: np.ndarray, pts_s: np.ndarray,
    vp_s: np.ndarray, d_arr: np.ndarray, box_extent: float, *, is_complex: bool,
) -> np.ndarray:
    da, dt = np.ascontiguousarray(d_arr, float), (
        np.complex128 if is_complex else float
    )
    dp, vpst, be = pts_t[:, None] - pts_s[None], vp_s.T, float(box_extent)
    out = np.empty((int(da.shape[0]), vp_t.shape[0], vp_s.shape[0]), dt)
    for i in range(int(da.shape[0])):
        ev = _tb.eval_kernel_direct(parsed, be * (da[i][None, None] + dp))
        out[i] = (vp_t @ np.asarray(ev, dt)) @ vpst
    return np.ascontiguousarray(out)

def _collocation_pt_mat(
    parsed: Any, pts: np.ndarray, vp: np.ndarray, w_pts: np.ndarray,
    box_extent: float, *, is_complex: bool, is_m2p: bool,
) -> np.ndarray:
    dt, wp = (np.complex128 if is_complex else float), np.ascontiguousarray(
        w_pts, float
    )
    df = (wp[:, None] - pts[None]) if is_m2p else (pts[:, None] - wp[None])
    ev = np.asarray(_tb.eval_kernel_direct(parsed, float(box_extent) * df), dt)
    return np.ascontiguousarray(ev @ vp.T if is_m2p else vp @ ev)

def _pack_axis_swaps_for_dim(
    dim: int, ws: tuple[np.ndarray, ...], wt: tuple[np.ndarray, ...], *,
    prefix: str, transpose_tgt: bool = False,
) -> tuple[np.ndarray, ...]:
    dv, dc = np.zeros((1, 1)), np.zeros((1, 1), np.int32)
    tags = (
        ("", "", "", ""), ("y2x", "", "x2y_t", ""), ("z2y", "z2x", "y2z_t", "x2z_t")
    )[dim - 1]
    if dim == 1:
        ms: tuple[np.ndarray | None, ...] = (None, None, None, None)
    elif dim == 2:
        ms = (ws[0], None, wt[0].T if transpose_tgt else wt[1], None)
    else:
        t0, t1 = (wt[0].T, wt[1].T) if transpose_tgt else (wt[2], wt[3])
        ms = (ws[0], ws[1], t0, t1)
    flat = tuple(
        a for m, tg in zip(ms, tags, strict=True)
        for a in (
            (dv.copy(), dc.copy()) if m is None
            else _tb.pack_sparse_block_verified(m, name=f"{prefix}_{tg}")
        )
    )
    _tb._freeze(*flat)
    return flat

def _assemble_svd_operators(
    *, basis: Any, parsed: Any, tol_key: float, box_extent_key: float,
    m2l_builder: Callable[..., np.ndarray], swaps_packed: tuple[np.ndarray, ...],
    use_full_signed: bool = False,
    axis_bases_fn: Callable[[int], tuple[Any, Any]] | None = None,
    has_custom_pde: bool = False,
) -> SVDOperators:
    d, qo = parsed.dim, _canonical_quadrant_offsets(parsed.dim)
    if use_full_signed:
        co, _, _ = _tq.canonical_list2_cone_tables(d)
        cps = []
        for ax in range(d):
            bt, bs = axis_bases_fn(ax) if axis_bases_fn else (basis, basis)
            on = co[2 * ax + 1].astype(float).copy()
            on[:, -1] *= -1.0
            da = np.ascontiguousarray(np.vstack([co[2 * ax].astype(float), on]))
            ta = m2l_builder(
                _rotate_parsed_kernel_for_axis(parsed, ax), bt, da,
                source_basis=bs, box_extent=box_extent_key,
            )
            cps.append(_compress_cone_pair_svd(ta, bt, tol_key, blocked=False))
        cone_pairs: tuple[SVDConePairOps, ...] = tuple(cps)
    elif (d == 1 and not parsed.is_isotropic) or (
        parsed.is_isotropic and not has_custom_pde
    ):
        if d == 1 and not parsed.is_isotropic:
            qo = np.ascontiguousarray([[2], [3], [-2], [-3]], np.int32)
        tq = m2l_builder(parsed, basis, qo.astype(float), box_extent=box_extent_key)
        cp0 = _compress_cone_pair_svd(tq, basis, tol_key)
        cone_pairs = tuple(cp0 for _ in range(d))
    else:
        if parsed.kind == "symbolic" and d in (2, 3):
            symbolic_kernel_axis_refl_signs(parsed)
        cone_pairs = tuple(
            _compress_cone_pair_svd(
                m2l_builder(
                    _rotate_parsed_kernel_for_axis(parsed, ax),
                    bt := (axis_bases_fn(ax)[0] if axis_bases_fn else basis),
                    qo.astype(float), box_extent=box_extent_key,
                ), bt, tol_key,
            ) for ax in range(d)
        )
    _tb._freeze(qo)
    isc = bool(parsed.is_complex or getattr(basis, "is_complex", False))
    return SVDOperators(
        basis, parsed, tol_key, isc, cone_pairs, *swaps_packed, qo,
        dim=d, full_signed_cones=use_full_signed,
    )

class _PermutedSymbolicKernel:
    def __init__(self, base: Any, perm: tuple[int, ...]) -> None:
        self.base, self.perm, self.dim = base, perm, int(base.dim)
        self.is_complex_valued = bool(getattr(base, "is_complex_valued", False))
    def _p(self, dv: Any) -> Any:
        return np.asarray([dv[i] for i in self.perm], object)
    def get_expression(self, dv: Any) -> Any:
        return self.base.get_expression(self._p(dv))
    def get_global_scaling_const(self) -> Any:
        return self.base.get_global_scaling_const()
    def postprocess_at_target(self, expr: Any, dv: Any) -> Any:
        return self.base.postprocess_at_target(expr, self._p(dv))

def symbolic_kernel_axis_refl_signs(parsed: Any) -> tuple[float, ...]:
    """Return global axis-reflection parities ``(+1.0 / -1.0)`` for 2D/3D."""
    d = parsed.dim
    pts = np.asarray(
        [[1.37, 2.51], [2.19, 1.13], [0.83, 3.07]] if d == 2
        else [[1.37, 2.51, 1.89], [2.19, 1.13, 2.73], [0.83, 3.07, 1.41]], float,
    )
    vp = np.asarray(_tb.eval_kernel_direct(parsed, pts))
    sc, sgns = max(float(np.max(np.abs(vp))), 1e-300), []
    for ax in range(d):
        pf = pts.copy()
        pf[:, ax] *= -1.0
        vn = np.asarray(_tb.eval_kernel_direct(parsed, pf))
        ee, eo = (
            float(np.max(np.abs(vn - vp))) / sc,
            float(np.max(np.abs(vn + vp))) / sc,
        )
        if ee <= 1e-10 or eo <= 1e-10:
            sgns.append(1.0 if ee <= 1e-10 else -1.0)
        else:
            raise ValueError(
                f"Symbolic {d}D kernel lacks reflection symmetry on axis {ax} "
                f"(even_err={ee:.2e}, odd_err={eo:.2e})."
            )
    return tuple(sgns)

def _rotate_parsed_kernel_for_axis(parsed: Any, axis_pair: int) -> Any:
    if axis_pair == 0 or parsed.is_isotropic:
        return parsed
    g2l: tuple[int, ...] = (
        (1, 0) if parsed.dim == 2 else ((1, 2, 0) if axis_pair == 1 else (2, 0, 1))
    )
    if parsed.tensor_comps:
        tc = tuple(g2l[c] for c in parsed.tensor_comps)
        return replace(parsed, tensor_comps=tc)
    if parsed.kind == "symbolic" and parsed.dim in (2, 3):
        pk = _PermutedSymbolicKernel(parsed.kernel, g2l)
        return replace(parsed, kernel=pk, tensor_comps=())
    return parsed

def build_svd_operators(
    order: int, parsed: Any, *, tol: float = 1e-9, box_extent: float = 1.0,
) -> SVDOperators:
    """Return cached :class:`SVDOperators` compressing all List-2 matrices."""
    d, p, tk = parsed.dim, int(order), float(f"{float(tol):.6g}")
    eff = 1.0 if parsed.is_homogeneous else float(f"{float(box_extent):.12g}")
    if (hit := _SVD_CACHE.get(key := (p, parsed, tk, eff))) is not None:
        return hit
    sig, po = parsed.sigma_at_extent(eff), parsed.pde_order
    bas = _tb.build_taylor_basis(p, pde_order=po, sigma_b=sig, dim=d)
    swm = _tb.build_taylor_axis_swaps(p, pde_order=po, sigma_b=sig, dim=d)
    sw = _pack_axis_swaps_for_dim(d, swm, swm, prefix="svd_swap", transpose_tgt=True)
    res = _assemble_svd_operators(
        basis=bas, parsed=parsed, tol_key=tk, box_extent_key=eff,
        m2l_builder=lambda pk, b, da, source_basis=None, box_extent=1.0: (
            _tb.build_taylor_m2l_matrices(pk, b, da, box_extent=box_extent)
        ),
        swaps_packed=sw,
    )
    return _tb._cache_put(_SVD_CACHE, key, res, maxsize=64)

def compute_m2l_memory_metrics(
    *, m2l_mode: str, order: int, n_modes: int, avg_cousins: float = 189.0,
    dtype_bytes: int = 8, monomial_ops: Any = None, svd_ops: Any = None,
    is_complex: bool = False, lifting_extra_bytes: int = 0,
) -> dict[str, Any]:
    """Compute M2L table-bytes-per-box and FLOP-to-byte intensity metrics."""
    sdt = float(dtype_bytes) / 8.0
    base = {"m2l_mode": m2l_mode, "order": int(order), "n_modes": int(n_modes)}

    def _common(d_op: int, tb: int, pf: str, fl: float, sb: float) -> dict[str, Any]:
        fb = int({1: 3, 2: 27, 3: 189}.get(d_op, 189) * ((2 * order + 1) ** d_op)
                 * 2 * dtype_bytes)
        return {
            **base, "dim": int(d_op), "table_bytes_total": tb,
            "sumpy_fft_table_bytes_baseline": fb,
            "table_compression_vs_sumpy_fft": round(fb / max(tb, 1.0), 2),
            f"{pf}_flops_per_box": round(fl, 1),
            f"{pf}_stream_bytes_per_box": round(sb, 1),
            f"{pf}_flop_per_byte": round(fl / max(sb, 1.0), 3),
        }

    if m2l_mode == "monomial_exp" and monomial_ops is not None:
        d_op, mc = monomial_ops.dim, monomial_ops.rule.mode_counts_by_axis
        prop = monomial_ops.helmholtz_prop_rule
        pmc: tuple[int, ...] = prop.mode_counts_by_axis if prop is not None else ()
        sbt = int((sum(mc) * 18 + sum(pmc) * 20) * dtype_bytes)
        co, _, _ = _tq.canonical_list2_cone_tables(d_op)
        db = int(sum(int(co[2 * a].shape[0]) * (mc[a] + (pmc[a] if pmc else 0))
                     for a in range(d_op)) * 2 * dtype_bytes)
        tb = sbt + round(
            (monomial_ops.table_bytes_f64 + int(lifting_extra_bytes)) * sdt
        )
        at = monomial_ops.rule.avg_mode_count + (
            float(sum(pmc)) / max(len(pmc), 1) if pmc else 0.0
        )
        sb = float(avg_cousins * at * 2 * dtype_bytes + sbt)
        res = {
            **_common(d_op, tb, "e2e", float(avg_cousins * at * 12.0), sb),
            "mode_counts_by_axis": mc, "avg_mode_count": round(at, 2),
            "separable_shift_table_bytes": sbt,
            "dense_shift_table_bytes_baseline": db,
            "shift_table_compression_ratio": round(db / max(sbt, 1.0), 2),
            "exp_bytes_per_box": int(2 * (sum(mc) + sum(pmc)) * 2 * dtype_bytes),
        }
        return {**res, "prop_mode_counts_by_axis": pmc} if pmc else res
    if m2l_mode == "svd" and svd_ops is not None:
        d_op, r, cf = svd_ops.dim, svd_ops.rank, (2 if is_complex else 1)
        fl = float(avg_cousins * 2 * r * r * (4 if is_complex else 1))
        sb = float(
            (avg_cousins * r + int(svd_ops.quad_offsets.shape[0]) * r * r / 64.0)
            * cf * dtype_bytes
        )
        return {
            **_common(d_op, round(svd_ops.table_bytes_f64 * sdt), "m2l", fl, sb),
            "svd_rank": int(r),
            "mode_compression_ratio": round(float(n_modes) / max(float(r), 1.0), 2),
        }
    return base
