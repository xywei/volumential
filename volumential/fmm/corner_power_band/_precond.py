# SPDX-License-Identifier: MIT
"""Block-diagonal local corner preconditioner and matrix-free 2D BIE operator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator

from . import basis as _bs, eval as _ev, geometry as _g, operator as _op
from .geometry import PolygonDomain2D
from .operator import CornerOptions


@dataclass(frozen=True)
class CornerBlockPreconditioner:
    """Block-diagonal local corner preconditioner ``M^{-1}`` for 2D BIEs."""

    domain: PolygonDomain2D
    kind: str
    pde: str
    param: float
    dtype: Any
    mode: str
    n_total: int
    corner_slices: tuple[slice, ...]
    block_lu: tuple[tuple[np.ndarray, np.ndarray], ...]
    block_matrices: tuple[np.ndarray, ...]
    block_inverses: tuple[np.ndarray, ...]
    n_unique_blocks: int
    options: CornerOptions
    panels_per_shortest_side: int

    def apply(self, vec: np.ndarray) -> np.ndarray:
        """Apply block-diagonal preconditioner ``M^{-1} vec``."""
        va = np.asarray(vec)
        v = np.asarray(va, dtype=np.result_type(self.dtype, va.dtype))
        out = v.copy()
        if self.mode == "compressed_coarse":
            for sl, r_inv in zip(
                self.corner_slices, self.block_inverses, strict=True,
            ):
                out[sl] = r_inv @ v[sl]
        else:
            for sl, lu_c in zip(self.corner_slices, self.block_lu, strict=True):
                out[sl] = lu_solve(lu_c, v[sl])
        return out

    def as_linear_operator(self) -> LinearOperator:
        """Return ``M^{-1}`` wrapped as a SciPy ``LinearOperator``."""
        lo_cls: Any = LinearOperator
        return lo_cls(
            (self.n_total, self.n_total),
            matvec=self.apply, matmat=self.apply, dtype=self.dtype,
        )

def _direct_pb_setup(
    domain: PolygonDomain2D, opts: CornerOptions, panels_per_shortest_side: int, *,
    cp=None, star_s=None, hc=None, cr=None,
) -> dict[str, Any]:
    """Build shared direct power-band mesh, basis, branch points, and slices."""
    kind = opts.kind.lower()
    nc, nv = opts.n_coarse, domain.num_vertices
    if cp is None or star_s is None or hc is None:
        cp, star_s, hc = _g._coarse_polygon_mesh(domain, panels_per_shortest_side)
    cr_a = 2.0 * hc if cr is None else cr
    pb = _bs.build_power_band_basis(
        band=opts.band, tol=opts.power_tol, kind=kind, n_coarse=nc,
        include_constant=opts.include_constant,
    )
    npb = pb.num_nodes
    sset = {idx for s in star_s for idx in range(s, s + 4)}
    mp = [p for i, p in enumerate(cp) if i not in sset]
    nm, nbr = len(mp) * nc, 2 * nv
    ntot = nbr * npb + nm
    bpts = [
        _g.BoundaryPoints2D(domain, c, br, float(cr_a[c]) * pb.nodes)
        for c in range(nv) for br in (0, 1)
    ]
    slb = [slice(i * npb, (i + 1) * npb) for i in range(nbr)]
    slm = slice(nbr * npb, ntot)
    scx = pb.nodes**pb.weight_exponent
    return {
        "pb": pb, "bpts": bpts, "slb": slb, "slm": slm, "mp": mp,
        "cr": cr_a, "scx": scx, "n_total": ntot, "nm": nm, "nbr": nbr,
    }

def _direct_corner_diag_block(
    dom: _g.PolygonDomain2D, ci: int, cr_c: float, pb: _bs.PowerBandCornerBasis,
    kind: str, pn: str, pv: float, dt: Any,
) -> np.ndarray:
    """Assemble the ``2*npb x 2*npb`` local diagonal block ``A_{cc}``."""
    npb = pb.num_nodes
    scx = pb.nodes**pb.weight_exponent
    bp0 = _g.BoundaryPoints2D(dom, ci, 0, cr_c * pb.nodes)
    bp1 = _g.BoundaryPoints2D(dom, ci, 1, cr_c * pb.nodes)
    yf0, wf0, em0 = _ev._pb_fine_quad_and_interp(dom, ci, 0, cr_c, pb)
    yf1, wf1, em1 = _ev._pb_fine_quad_and_interp(dom, ci, 1, cr_c, pb)

    def _blk(xp: _g.BoundaryPoints2D, yf, wf, em) -> np.ndarray:
        km = _g._bie_kernel_matrix(xp, yf, kind, pde=pn, param=pv)
        return scx[:, None] * ((km * wf[None, :]) @ em)

    a_cc = np.eye(2 * npb, dtype=dt)
    if dom.curvatures[int(bp0.side[0])] != 0.0:
        a_cc[:npb, :npb] += _blk(bp0, yf0, wf0, em0)
    if dom.curvatures[int(bp1.side[0])] != 0.0:
        a_cc[npb:, npb:] += _blk(bp1, yf1, wf1, em1)
    a_cc[:npb, npb:] = _blk(bp0, yf1, wf1, em1)
    a_cc[npb:, :npb] = _blk(bp1, yf0, wf0, em0)
    return a_cc

def build_corner_block_preconditioner(
    domain: PolygonDomain2D,
    *,
    options: CornerOptions | None = None,
    panels_per_shortest_side: int = 4,
    use_compressed_coarse: bool = False,
) -> CornerBlockPreconditioner:
    """Build a block-diagonal local corner preconditioner for a 2D polygon."""
    opts = _op.CornerOptions() if options is None else options
    kind = opts.kind.lower()
    if kind not in ("dirichlet", "neumann"):
        raise ValueError(f"Unsupported kind {opts.kind!r}")
    pn, pv = _g._validate_pde(opts.pde, opts.param)
    dt, nc, nv = _g._pde_dtype(pn), opts.n_coarse, domain.num_vertices
    cp, star_s, hc = _g._coarse_polygon_mesh(domain, panels_per_shortest_side)
    cr = 2.0 * hc
    if (
        opts.basis == "power_band" and opts.outer_shells == 0
        and not use_compressed_coarse
    ):
        meta = _direct_pb_setup(
            domain, opts, panels_per_shortest_side, cp=cp, star_s=star_s,
            hc=hc, cr=cr,
        )
        pb = meta["pb"]
        npb = pb.num_nodes
        slices = tuple(slice(2 * c * npb, 2 * (c + 1) * npb) for c in range(nv))
        memo: dict[tuple[float, ...], tuple[np.ndarray, Any]] = {}
        lus, mats = [], []
        for c in range(nv):
            k0 = float(domain.curvatures[c])
            k1 = float(domain.curvatures[(c - 1) % nv])
            rk = (
                0.0 if (pn == "laplace" and k0 == 0.0 and k1 == 0.0)
                else round(float(cr[c]), 11)
            )
            key = (round(float(domain.opening_angles[c]), 11), k0, k1, rk)
            if key not in memo:
                blk = _direct_corner_diag_block(
                    domain, c, float(cr[c]), pb, kind, pn, pv, dt,
                )
                memo[key] = (blk, lu_factor(blk))
            blk_c, lu_c = memo[key]
            mats.append(blk_c)
            lus.append(lu_c)
        return CornerBlockPreconditioner(
            domain, kind, pn, pv, dt, "direct_power_band", meta["n_total"],
            slices, tuple(lus), tuple(mats), (), len(memo), opts,
            panels_per_shortest_side,
        )
    blocks, n_uniq = _op._build_compressed_corner_blocks(
        domain, opts, hc, cr, pn, pv, dt,
    )
    invs = tuple(b.compressed_inverse.astype(dt, copy=False) for b in blocks)
    return CornerBlockPreconditioner(
        domain, kind, pn, pv, dt, "compressed_coarse", len(cp) * nc,
        tuple(slice(s * nc, (s + 4) * nc) for s in star_s), (), (), invs,
        n_uniq, opts, panels_per_shortest_side,
    )

def build_corner_bie_linear_operator(
    domain: PolygonDomain2D,
    *,
    options: CornerOptions | None = None,
    panels_per_shortest_side: int = 4,
    preconditioner: CornerBlockPreconditioner | None = None,
    right_preconditioned: bool = True,
) -> tuple[LinearOperator, CornerBlockPreconditioner, dict[str, Any]]:
    """Build a matrix-free 2D corner BIE ``LinearOperator``."""
    opts = _op.CornerOptions() if options is None else options
    precond = (
        build_corner_block_preconditioner(
            domain, options=opts,
            panels_per_shortest_side=panels_per_shortest_side,
            use_compressed_coarse=False,
        )
        if preconditioner is None else preconditioner
    )
    if precond.mode != "direct_power_band":
        raise ValueError(
            "build_corner_bie_linear_operator currently requires "
            "mode='direct_power_band' (outer_shells=0, basis='power_band').",
        )
    if (
        precond.domain is not domain
        or precond.panels_per_shortest_side != panels_per_shortest_side
        or (options is not None and precond.options != opts)
    ):
        raise ValueError(
            "Supplied preconditioner does not match domain/options/mesh.",
        )
    kind, pn, pv, dt = precond.kind, precond.pde, precond.param, precond.dtype
    meta = _direct_pb_setup(domain, precond.options, panels_per_shortest_side)
    pb, bpts, slb, slm = meta["pb"], meta["bpts"], meta["slb"], meta["slm"]
    mp, cr, scx, ntot = meta["mp"], meta["cr"], meta["scx"], meta["n_total"]
    nm, nbr, npb, nv = meta["nm"], meta["nbr"], pb.num_nodes, domain.num_vertices
    yfar = [
        _g.BoundaryPoints2D(domain, c, br, float(cr[c]) * pb.far_nodes)
        for c in range(nv) for br in (0, 1)
    ]
    xm, wm = (
        _g._panel_points(domain, mp, precond.options.n_coarse)
        if nm > 0 else (None, np.empty(0))
    )
    sw = np.sqrt(wm) if nm > 0 else np.empty(0, dtype=float)
    use_rank1 = kind == "neumann" and pn == "laplace"
    ones, scale_vec = np.empty(0, float), np.empty(0, float)
    if use_rank1:
        ones = np.zeros(ntot, dtype=float)
        if nm > 0:
            ones[slm] = sw
        for i in range(nbr):
            ones[slb[i]] = float(cr[i // 2]) * np.sum(pb.far_matrix, axis=0)
        scale_vec = np.concatenate([np.tile(scx, nbr), sw])

    def _matvec(vec: np.ndarray) -> np.ndarray:
        va = np.asarray(vec)
        rdt = np.result_type(dt, va.dtype)
        v = np.asarray(va, dtype=rdt)
        w = precond.apply(v) if right_preconditioned else v
        out = np.zeros_like(w, dtype=rdt)
        is_2d = w.ndim == 2
        sc_b, sw_b = (scx[:, None], sw[:, None]) if is_2d else (scx, sw)
        for c, sl_c in enumerate(precond.corner_slices):
            out[sl_c] = (
                v[sl_c] if right_preconditioned
                else precond.block_matrices[c] @ w[sl_c]
            )
        q_far = [
            float(cr[i // 2]) * (pb.far_matrix @ w[slb[i]]) for i in range(nbr)
        ]
        for j in range(nbr):
            cj = j // 2
            acc_j = np.zeros((npb, *w.shape[1:]), dtype=rdt)
            for i in range(nbr):
                if i // 2 != cj:
                    acc_j += _g._bie_kernel_matrix(
                        bpts[j], yfar[i], kind, pde=pn, param=pv,
                    ) @ q_far[i]
            if xm is not None:
                acc_j += _g._bie_kernel_matrix(
                    bpts[j], xm, kind, pde=pn, param=pv,
                ) @ (sw_b * w[slm])
            out[slb[j]] += sc_b * acc_j
        if xm is not None:
            out[slm] = w[slm]
            w_mid = sw_b * w[slm]
            for st in range(0, nm, 128):
                en = min(st + 128, nm)
                xt_c = _g.BoundaryPoints2D(
                    domain, xm.corner[st:en], xm.branch[st:en], xm.r[st:en],
                )
                km_mm = _g._bie_kernel_matrix(xt_c, xm, kind, pde=pn, param=pv)
                out[slm.start + st : slm.start + en] += sw_b[st:en] * (km_mm @ w_mid)
            for i in range(nbr):
                out[slm] += sw_b * (
                    _g._bie_kernel_matrix(xm, yfar[i], kind, pde=pn, param=pv)
                    @ q_far[i]
                )
        if use_rank1:
            if is_2d:
                out += scale_vec[:, None] * (ones @ w)[None, :]
            else:
                out += np.dot(ones, w) * scale_vec
        return out

    lo_cls: Any = LinearOperator
    linop = lo_cls((ntot, ntot), matvec=_matvec, matmat=_matvec, dtype=dt)
    meta.update({"xm": xm, "sw": sw})
    return linop, precond, meta
