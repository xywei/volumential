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
    """Block-diagonal local corner preconditioner ``M^{-1}`` for 2D BIEs.

    Each corner ``c`` owns a local diagonal block ``A_{cc} = I + K_{cc}``
    capturing the singular/near-singular opposite-branch interaction inside
    corner ``c``.  Applying ``M^{-1}`` resolves every corner singularity in a
    single local solve, reducing multi-corner GMRES iteration counts to
    smooth-body levels (~1.0x--1.3x) independent of corner count or sharpness.
    """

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
        arr = np.asarray(vec)
        dt = np.result_type(self.dtype, arr.dtype)
        v = np.asarray(arr, dtype=dt).ravel()
        out = v.copy()
        if self.mode == "compressed_coarse":
            for sl, r_inv in zip(
                self.corner_slices, self.block_inverses, strict=True,
            ):
                out[sl] = r_inv @ v[sl]
        else:
            for sl, lu_c in zip(
                self.corner_slices, self.block_lu, strict=True,
            ):
                out[sl] = lu_solve(lu_c, v[sl])
        return out.reshape(arr.shape) if arr.ndim == 2 else out

    def as_linear_operator(self) -> LinearOperator:
        """Return ``M^{-1}`` wrapped as a SciPy ``LinearOperator``."""
        lo_cls: Any = LinearOperator
        return lo_cls(
            (self.n_total, self.n_total),
            matvec=self.apply,
            dtype=self.dtype,
        )


def _direct_corner_diag_block(
    dom: _g.PolygonDomain2D,
    ci: int,
    cr_c: float,
    pb: _bs.PowerBandCornerBasis,
    kind: str,
    pn: str,
    pv: float,
    dt: Any,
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
    """Build a block-diagonal local corner preconditioner for a 2D polygon.

    Parameters
    ----------
    domain:
        2D polygonal or circular-arc domain.
    options:
        Corner discretization options (basis, kind, PDE, tolerance, order).
    panels_per_shortest_side:
        Coarse mesh density parameter matching
        :func:`~volumential.fmm.corner_power_band.solve_polygon_laplace_power_band`.
    use_compressed_coarse:
        When ``True`` (or when ``options.outer_shells > 0`` /
        ``options.basis == "dyadic_rcip"``), build the RCIP compressed-coarse
        block preconditioner ``diag(R_0, ..., R_{V-1}, I)``.  Otherwise build
        the LU-factored direct power-band corner block preconditioner
        ``diag(A_{00}^{-1}, ..., A_{V-1,V-1}^{-1}, I)``.
    """
    opts = _op.CornerOptions() if options is None else options
    kind = opts.kind.lower()
    if kind not in ("dirichlet", "neumann"):
        raise ValueError(f"Unsupported kind {opts.kind!r}")
    pn, pv = _g._validate_pde(opts.pde, opts.param)
    dt, nc = _g._pde_dtype(pn), opts.n_coarse
    cp, star_s, hc = _g._coarse_polygon_mesh(domain, panels_per_shortest_side)
    cr = 2.0 * hc
    nv = domain.num_vertices
    sset = {idx for s in star_s for idx in range(s, s + 4)}
    mp = [p for i, p in enumerate(cp) if i not in sset]

    is_direct = (
        opts.basis == "power_band"
        and opts.outer_shells == 0
        and not use_compressed_coarse
    )
    if is_direct:
        pb = _bs.build_power_band_basis(
            band=opts.band,
            tol=opts.power_tol,
            kind=kind,
            n_coarse=nc,
            include_constant=opts.include_constant,
        )
        npb = pb.num_nodes
        ntot = 2 * nv * npb + len(mp) * nc
        slices = tuple(
            slice(2 * c * npb, 2 * (c + 1) * npb) for c in range(nv)
        )
        memo: dict[tuple[float, ...], tuple[np.ndarray, Any]] = {}
        lus: list[tuple[np.ndarray, np.ndarray]] = []
        mats: list[np.ndarray] = []
        for c in range(nv):
            k0 = float(domain.curvatures[c])
            k1 = float(domain.curvatures[(c - 1) % nv])
            rk = (
                0.0
                if (pn == "laplace" and k0 == 0.0 and k1 == 0.0)
                else float(cr[c])
            )
            key = (float(domain.opening_angles[c]), k0, k1, rk)
            if key not in memo:
                blk = _direct_corner_diag_block(
                    domain, c, float(cr[c]), pb, kind, pn, pv, dt,
                )
                memo[key] = (blk, lu_factor(blk))
            blk_c, lu_c = memo[key]
            mats.append(blk_c)
            lus.append(lu_c)
        return CornerBlockPreconditioner(
            domain=domain,
            kind=kind,
            pde=pn,
            param=pv,
            dtype=dt,
            mode="direct_power_band",
            n_total=ntot,
            corner_slices=slices,
            block_lu=tuple(lus),
            block_matrices=tuple(mats),
            block_inverses=(),
            n_unique_blocks=len(memo),
            options=opts,
            panels_per_shortest_side=panels_per_shortest_side,
        )

    # Compressed coarse RCIP mode
    from . import solver as _so

    ntot = len(cp) * nc
    slices = tuple(slice(s * nc, (s + 4) * nc) for s in star_s)
    memo_r: dict[tuple[Any, ...], np.ndarray] = {}
    invs: list[np.ndarray] = []
    for c in range(nv):
        om, hcr = float(domain.opening_angles[c]), float(cr[c])
        rk = 0.0 if pn == "laplace" else round(hcr, 11)
        if domain.curvatures[c] == 0.0 and domain.curvatures[(c - 1) % nv] == 0.0:
            km: tuple[Any, ...] = (opts.basis, round(om, 11), opts.outer_shells, rk)
            if km not in memo_r:
                blk_op = (
                    _op.build_power_band_corner_operator(om, opts, corner_radius=hcr)
                    if opts.basis == "power_band"
                    else _op.build_dyadic_rcip_corner_operator(
                        om, kind=kind, n_coarse=nc, pde=pn, param=pv,
                        corner_radius=hcr,
                    )
                )
                memo_r[km] = blk_op.compressed_inverse.astype(dt, copy=False)
            invs.append(memo_r[km])
        elif opts.basis == "power_band":
            blk_op = _so._build_curved_corner_operator_hybrid(
                domain, c, float(hc[c]), opts,
            )
            invs.append(blk_op.compressed_inverse.astype(dt, copy=False))
        else:
            mc = max(opts.outer_shells, 24)
            br = _op.build_dyadic_rcip_corner_operator(om, kind=kind, n_coarse=nc)
            rc, _ = _so._advance_curved_shells_ccw(
                domain, c, float(hc[c]), br.compressed_inverse, mc, nc, kind, pn, pv,
            )
            invs.append(rc.astype(dt, copy=False))
    return CornerBlockPreconditioner(
        domain=domain,
        kind=kind,
        pde=pn,
        param=pv,
        dtype=dt,
        mode="compressed_coarse",
        n_total=ntot,
        corner_slices=slices,
        block_lu=(),
        block_matrices=(),
        block_inverses=tuple(invs),
        n_unique_blocks=max(len(memo_r), 1),
        options=opts,
        panels_per_shortest_side=panels_per_shortest_side,
    )


def build_corner_bie_linear_operator(
    domain: PolygonDomain2D,
    *,
    options: CornerOptions | None = None,
    panels_per_shortest_side: int = 4,
    preconditioner: CornerBlockPreconditioner | None = None,
    right_preconditioned: bool = True,
) -> tuple[LinearOperator, CornerBlockPreconditioner, dict[str, Any]]:
    """Build a matrix-free 2D corner BIE ``LinearOperator``.

    Assembles **zero** global ``N x N`` dense matrices.  Per-corner diagonal
    blocks are stored in ``O(V * n_pb^2)`` inside the returned
    :class:`CornerBlockPreconditioner`, while all cross-corner and mid-side
    interactions are evaluated on the fly in ``matvec`` via far-panel
    quadrature nodes and Loopty-accelerated 2D kernels.

    Returns ``(linop, preconditioner, meta)`` where ``meta`` holds the
    boundary points, scaling vectors, and panel metadata needed to build RHS
    vectors and expand solutions without re-meshing.
    """
    opts = _op.CornerOptions() if options is None else options
    precond = (
        build_corner_block_preconditioner(
            domain,
            options=opts,
            panels_per_shortest_side=panels_per_shortest_side,
            use_compressed_coarse=False,
        )
        if preconditioner is None
        else preconditioner
    )
    if precond.mode != "direct_power_band":
        raise ValueError(
            "build_corner_bie_linear_operator currently requires "
            "mode='direct_power_band' (outer_shells=0, basis='power_band')."
        )
    if preconditioner is not None:
        pde_opt, param_opt = _g._validate_pde(opts.pde, opts.param)
        if (
            precond.domain is not domain
            or precond.kind != opts.kind.lower()
            or precond.pde != pde_opt
            or precond.param != param_opt
            or precond.panels_per_shortest_side != panels_per_shortest_side
        ):
            raise ValueError(
                "Supplied CornerBlockPreconditioner does not match domain, "
                "options, or panels_per_shortest_side."
            )
    kind, pn, pv, dt = precond.kind, precond.pde, precond.param, precond.dtype
    nc = opts.n_coarse
    cp, star_s, hc = _g._coarse_polygon_mesh(domain, panels_per_shortest_side)
    cr = 2.0 * hc
    pb = _bs.build_power_band_basis(
        band=opts.band,
        tol=opts.power_tol,
        kind=kind,
        n_coarse=nc,
        include_constant=opts.include_constant,
    )
    npb, nv = pb.num_nodes, domain.num_vertices
    sset = {idx for s in star_s for idx in range(s, s + 4)}
    mp = [p for i, p in enumerate(cp) if i not in sset]
    nm, nbr = len(mp) * nc, 2 * nv
    ntot = nbr * npb + nm
    bpts = [
        _g.BoundaryPoints2D(domain, c, br, float(cr[c]) * pb.nodes)
        for c in range(nv)
        for br in (0, 1)
    ]
    yfar = [
        _g.BoundaryPoints2D(domain, c, br, float(cr[c]) * pb.far_nodes)
        for c in range(nv)
        for br in (0, 1)
    ]
    slb = [slice(i * npb, (i + 1) * npb) for i in range(nbr)]
    slm = slice(nbr * npb, ntot)
    scx = pb.nodes**pb.weight_exponent
    xm, wm = _g._panel_points(domain, mp, nc) if nm > 0 else (None, np.empty(0))
    sw = np.sqrt(wm) if nm > 0 else np.empty(0, dtype=float)

    # Precompute rank-1 nullspace vector for Neumann Laplace (O(N) storage)
    use_rank1 = kind == "neumann" and pn == "laplace"
    if use_rank1:
        ones = np.zeros(ntot, dtype=float)
        if nm > 0:
            ones[slm] = sw
        for i in range(nbr):
            ones[slb[i]] = float(cr[i // 2]) * np.sum(pb.far_matrix, axis=0)
        scale_vec = np.concatenate([np.tile(scx, nbr), sw])
    else:
        ones = np.empty(0, dtype=float)
        scale_vec = np.empty(0, dtype=float)

    def _matvec(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec)
        v = np.asarray(arr, dtype=dt).ravel()
        w = precond.apply(v) if right_preconditioned else v
        out = np.zeros(ntot, dtype=dt)

        # 1. Local corner diagonal blocks: A_cc @ w_c (== v_c if right-precond)
        for c, sl_c in enumerate(precond.corner_slices):
            if right_preconditioned:
                out[sl_c] = v[sl_c]
            else:
                out[sl_c] = precond.block_matrices[c] @ w[sl_c]

        # 2. Precompute far source weights q_far[i] = cr[ci] * far_matrix @ w_i
        q_far = [
            float(cr[i // 2]) * (pb.far_matrix @ w[slb[i]]) for i in range(nbr)
        ]
        # 3. Cross-corner interactions: target branch j <- source branch i
        for j in range(nbr):
            cj = j // 2
            acc_j = np.zeros(npb, dtype=dt)
            for i in range(nbr):
                if i // 2 == cj:
                    continue
                km = _g._bie_kernel_matrix(
                    bpts[j], yfar[i], kind, pde=pn, param=pv,
                )
                acc_j += km @ q_far[i]
            if xm is not None:
                km_m = _g._bie_kernel_matrix(
                    bpts[j], xm, kind, pde=pn, param=pv,
                )
                acc_j += km_m @ (sw * w[slm])
            out[slb[j]] += scx * acc_j

        # 4. Mid-side panel targets (O(nm) chunked, zero global N x N storage)
        if xm is not None:
            out[slm] = w[slm]
            w_mid = sw * w[slm]
            # Mid-to-mid in chunks to avoid O(N^2) dense allocation
            chunk = 128
            for st in range(0, nm, chunk):
                en = min(st + chunk, nm)
                xt_c = _g.BoundaryPoints2D(
                    domain, xm.corner[st:en], xm.branch[st:en], xm.r[st:en],
                )
                km_mm = _g._bie_kernel_matrix(
                    xt_c, xm, kind, pde=pn, param=pv,
                )
                out[slm.start + st : slm.start + en] += sw[st:en] * (
                    km_mm @ w_mid
                )
            for i in range(nbr):
                km_mb = _g._bie_kernel_matrix(
                    xm, yfar[i], kind, pde=pn, param=pv,
                )
                out[slm] += sw * (km_mb @ q_far[i])

        # 5. Neumann Laplace rank-1 nullspace stabilization
        if use_rank1:
            out += float(np.dot(ones, w)) * scale_vec
        return out.reshape(arr.shape) if arr.ndim == 2 else out

    lo_cls: Any = LinearOperator
    linop = lo_cls((ntot, ntot), matvec=_matvec, dtype=dt)
    meta: dict[str, Any] = {
        "pb": pb,
        "bpts": bpts,
        "slb": slb,
        "slm": slm,
        "mp": mp,
        "xm": xm,
        "sw": sw,
        "cr": cr,
        "scx": scx,
        "n_total": ntot,
    }
    return linop, precond, meta
