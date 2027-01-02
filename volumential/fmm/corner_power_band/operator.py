# SPDX-License-Identifier: MIT
"""RCIP-compatible corner options, compressed operators, and dyadic recursion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from ..recursive_3d_rcip.primitives import step_prolongation_1d
from . import _dd_linalg as _dd, basis as _bs, geometry as _g


@dataclass(frozen=True)
class CornerOptions:
    """Configuration for a 2D corner discretization and RCIP interface."""

    basis: str = "power_band"
    band: tuple[float, float] = (0.5, 50.0)
    power_tol: float = 1e-15
    kind: str = "dirichlet"
    n_coarse: int = 16
    split_corner_value: bool = True
    project_rings: bool = True
    outer_shells: int = 0
    include_constant: bool | None = None
    pde: str = "laplace"
    param: float = 0.0

@dataclass(frozen=True)
class _DyadicShellLevel:
    u_mat: np.ndarray
    v_mat: np.ndarray
    x_mat: np.ndarray
    r_prev: np.ndarray
    scale_factor: float

def _pb_opts(opts, pn, pv, *, kind=None, outer_shells=None, include_constant=None):
    return CornerOptions(
        basis="power_band", band=opts.band, power_tol=opts.power_tol,
        kind=opts.kind if kind is None else kind, n_coarse=opts.n_coarse,
        outer_shells=opts.outer_shells if outer_shells is None else outer_shells,
        include_constant=(
            opts.include_constant if include_constant is None else include_constant
        ), pde=pn, param=pv,
    )

def _rcip_prolong_restrict_1d(n: int):
    interp, pw = step_prolongation_1d(n)
    return interp, pw.T

def _rcip_step_ccw(r_prev, u_mat, v_mat, d_oo, i1, r1):
    n, m = i1.shape[1], 2 * i1.shape[1]
    va, au = v_mat @ r_prev, r_prev @ u_mat
    xm = np.linalg.inv(d_oo - va @ u_mat)
    gm = np.vstack([r1.T @ au[:m], r1.T @ au[m:]]) @ xm
    vap = np.hstack([va[:, :m] @ i1, va[:, m:] @ i1])
    rl = np.vstack([r1.T @ r_prev[:m], r1.T @ r_prev[m:]])
    rc = np.hstack([rl[:, :m] @ i1, rl[:, m:] @ i1])
    rn = np.empty((4 * n, 4 * n), dtype=np.result_type(r_prev, d_oo))
    inn, out = np.r_[n : 3 * n], np.r_[0:n, 3 * n : 4 * n]
    rn[np.ix_(inn, inn)] = rc + gm @ vap
    rn[np.ix_(inn, out)], rn[np.ix_(out, inn)] = -gm, -xm @ vap
    rn[np.ix_(out, out)] = xm
    return rn, xm

def _march_ccw_shells(r_init, n_shells: int, nc: int, blocks_fn):
    i1, r1 = _rcip_prolong_restrict_1d(nc)
    rc, lvls = r_init, []
    for idx in range(n_shells):
        sf = 2.0 ** (idx + 1 - n_shells)
        um, vm, doo = blocks_fn(sf)
        rn, xm = _rcip_step_ccw(rc, um, vm, doo, i1, r1)
        lvls.append(_DyadicShellLevel(um, vm, xm, rc, sf))
        rc = rn
    return rc, lvls

def _wedge_opposite_kernel(
    r_tgt, r_src, opening_angle: float, kind: str, *, pde="laplace", param=0.0,
):
    so, sh = math.sin(opening_angle), math.sin(0.5 * opening_angle)
    rt, rs = r_tgt[:, None], r_src[None, :]
    r2 = (rt - rs) ** 2 + (4.0 * sh * sh) * rt * rs
    base = (so / math.pi) * (rt / r2 if kind == "dirichlet" else -rs / r2)
    return (
        base if pde == "laplace"
        else (_g._kernel_alpha(np.sqrt(r2), pde, param) * base)
    )

def _wedge_6panel_blocks_ccw(
    om: float, nc: int, kind: str, *, aspect_ratio: float = 1.0,
    pde="laplace", param=0.0, shell_radius: float = 0.5,
):
    pn, pv = _g._validate_pde(pde, param)
    dt, (gx, gw, _) = _g._pde_dtype(pn), _dd._gauss_legendre_rule(nc)
    ph, arp = 2.0 * float(shell_radius), aspect_ratio * 2.0 * float(shell_radius)
    specs = (
        (1, 1.0, 2.0, arp), (1, 0.5, 1.0, arp), (1, 0.0, 0.5, arp),
        (0, 0.0, 0.5, ph), (0, 0.5, 1.0, ph), (0, 1.0, 2.0, ph),
    )
    rl = [
        sc * (0.5 * (a + b) + 0.5 * (b - a) * (1.0 if br == 0 else -1.0) * gx)
        for br, a, b, sc in specs
    ]
    wl = [sc * 0.5 * (b - a) * gw for _, a, b, sc in specs]
    kf = np.zeros((6 * nc, 6 * nc), dt)
    for i, spi in enumerate(specs):
        si = slice(i * nc, (i + 1) * nc)
        for j, spj in enumerate(specs):
            if spi[0] != spj[0]:
                kw = _wedge_opposite_kernel(rl[i], rl[j], om, kind, pde=pn, param=pv)
                kf[si, slice(j * nc, (j + 1) * nc)] = kw * wl[j][None, :]
    inn, out = np.r_[nc : 5 * nc], np.r_[0:nc, 5 * nc : 6 * nc]
    return (
        kf[np.ix_(inn, inn)], kf[np.ix_(inn, out)], kf[np.ix_(out, inn)],
        np.eye(2 * nc, dtype=dt) + kf[np.ix_(out, out)],
    )

def _ccw_to_rcip3d_permutation(n_coarse: int) -> np.ndarray:
    n = n_coarse
    return np.concatenate([
        np.arange(2 * n, 3 * n), np.arange(n, 2 * n)[::-1],
        np.arange(3 * n, 4 * n), np.arange(0, n)[::-1],
    ])

def _validate_ordering(panel_ordering: str) -> None:
    if panel_ordering not in ("ccw", "rcip_3d"):
        raise ValueError(f"Unsupported panel_ordering {panel_ordering!r}")

def _wedge_shell_cb(om, nc, kind, ar, pde, pv, cr):
    if pde == "laplace":
        blk = _wedge_6panel_blocks_ccw(om, nc, kind, aspect_ratio=ar)[1:]
        return lambda _sf: blk
    return lambda sf: _wedge_6panel_blocks_ccw(
        om, nc, kind, aspect_ratio=ar, pde=pde, param=pv,
        shell_radius=0.25 * cr * sf,
    )[1:]

def _antidiag(b01, b10, eye=False):
    r0, c0, r1, c1, dt = *b01.shape, *b10.shape, b01.dtype
    z0 = np.eye(r0, dtype=dt) if eye else np.zeros((r0, c1), dt)
    z1 = np.eye(r1, dtype=dt) if eye else np.zeros((r1, c0), dt)
    return np.block([[z0, b01], [b10, z1]])

@dataclass(frozen=True)
class CornerBlock:
    """Compressed corner operator ``R`` and expansion handle for a 2D corner."""

    opening_angle: float
    kind: str
    basis_type: str
    n_coarse: int
    panel_ordering: str
    aspect_ratio: float
    prolongation: np.ndarray | None
    compressed_inverse: np.ndarray
    inner_matrix: np.ndarray | None
    inner_lu: tuple[np.ndarray, np.ndarray] | None
    power_basis: _bs.PowerBandCornerBasis | None
    outer_shells: int
    coupled_star_lu: tuple[np.ndarray, np.ndarray] | None = None
    rcip_levels: tuple[_DyadicShellLevel, ...] | None = None
    rcip_fixed_blocks: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    ] | None = None

    def expand(
        self, coarse_rhs: np.ndarray, *, corner_radius: float = 1.0,
        project_rings: bool = False, deep_levels: int = 45,
    ) -> list[tuple[int, float, float, np.ndarray]]:
        """Expand coarse star RHS values into fine panel density samples."""
        dt = np.result_type(np.asarray(coarse_rhs), self.compressed_inverse)
        y = np.asarray(coarse_rhs, dtype=dt).copy()
        n, hs1, hc = self.n_coarse, self.aspect_ratio, float(corner_radius)
        if self.panel_ordering == "rcip_3d":
            yc = np.empty_like(y)
            yc[_ccw_to_rcip3d_permutation(n)] = y
            y = yc
        i1, _ = _rcip_prolong_restrict_1d(n)
        e1 = _dd._legendre_interp_matrix(n, np.array([1.0]))[0]
        e0 = _dd._legendre_interp_matrix(n, np.array([-1.0]))[0]

        def _proj(v):
            o = v.copy()
            o[: 2 * n] -= e1 @ o[n : 2 * n]
            o[2 * n :] -= e0 @ o[2 * n : 3 * n]
            return o

        out: list[tuple[int, float, float, np.ndarray]] = []
        steps = [
            (lv.u_mat, lv.v_mat, lv.x_mat, lv.r_prev)
            for lv in reversed(self.rcip_levels or ())
        ]
        if self.basis_type == "dyadic_rcip" and self.rcip_fixed_blocks is not None:
            um, vm, rs, xs = self.rcip_fixed_blocks
            steps.extend([(um, vm, xs, rs)] * max(0, deep_levels - len(steps)))
        if steps and project_rings:
            y = _proj(y)
        for um, vm, xm, rm in steps:
            pv = np.concatenate([i1 @ y[n : 2 * n], i1 @ y[2 * n : 3 * n]])
            wo = xm @ (np.concatenate([y[:n], y[3 * n :]]) - vm @ (rm @ pv))
            y = _proj(pv - um @ wo) if project_rings else (pv - um @ wo)
            out.extend([
                (1, 0.5 * hc * hs1, hc * hs1, wo[:n]), (0, 0.5 * hc, hc, wo[n:]),
            ])
            hc *= 0.5
        if self.basis_type == "dyadic_rcip":
            r0 = (
                self.rcip_fixed_blocks[2] if self.rcip_fixed_blocks is not None
                else (self.rcip_levels[0].r_prev if self.rcip_levels
                      else self.compressed_inverse)
            )
            tv = r0 @ y
            return [
                *out, (1, 0.5 * hc * hs1, hc * hs1, tv[:n]),
                (1, 0.0, 0.5 * hc * hs1, tv[n : 2 * n]),
                (0, 0.0, 0.5 * hc, tv[2 * n : 3 * n]),
                (0, 0.5 * hc, hc, tv[3 * n :]),
            ]
        assert self.power_basis is not None and self.prolongation is not None
        assert self.coupled_star_lu is not None
        pb, pc = self.power_basis, self.prolongation
        if self.panel_ordering == "rcip_3d":
            pc = np.empty_like(self.prolongation)
            pc[:, _ccw_to_rcip3d_permutation(n)] = self.prolongation
        sol = lu_solve(self.coupled_star_lu, pc @ y)
        nb, nf, ed = pb.num_nodes, pb.n_fine_per_panel, pb.fine_edges
        out.extend([
            (1, 0.5 * hc * hs1, hc * hs1, sol[2 * nb : 2 * nb + n]),
            (0, 0.5 * hc, hc, sol[2 * nb + n :]),
        ])
        hi = 0.5 * hc
        r1, r0 = pb.fine_interp @ sol[:nb], pb.fine_interp @ sol[nb : 2 * nb]
        for q in range(len(ed) - 1):
            sl, ae, be = slice(q * nf, (q + 1) * nf), float(ed[q]), float(ed[q + 1])
            out.extend([
                (1, hi * hs1 * ae, hi * hs1 * be, r1[sl][::-1]),
                (0, hi * ae, hi * be, r0[sl]),
            ])
        return out

def build_power_band_corner_operator(
    opening_angle: float, options: CornerOptions | None = None, *,
    panel_ordering: str = "ccw", aspect_ratio: float = 1.0,
    corner_radius: float = 1.0,
) -> CornerBlock:
    """Build the power-band compressed corner operator ``R`` for a 2D wedge."""
    if not (0.0 < opening_angle < 2.0 * math.pi) or aspect_ratio <= 0.0:
        raise ValueError("opening_angle must be in (0, 2*pi) and aspect_ratio > 0")
    _validate_ordering(panel_ordering)
    opts = CornerOptions() if options is None else options
    pn, pv = _g._validate_pde(opts.pde, opts.param)
    dt = _g._pde_dtype(pn)
    pb = _bs.build_power_band_basis(
        band=opts.band, tol=opts.power_tol, kind=opts.kind,
        n_coarse=opts.n_coarse, include_constant=opts.include_constant,
    )
    nb, nc, sct = pb.num_nodes, opts.n_coarse, pb.nodes**pb.weight_exponent
    ht = (
        1.0 if pn == "laplace"
        else float(corner_radius) * (2.0 ** -opts.outer_shells)
    )
    h0, h1 = 0.5 * ht, 0.5 * ht * aspect_ratio
    rt1, rs1, ws1 = h1 * pb.nodes, h1 * pb.fine_nodes, h1 * pb.fine_weights
    rt0, rs0, ws0 = h0 * pb.nodes, h0 * pb.fine_nodes, h0 * pb.fine_weights

    def _wk(rt, rs, ws):
        return _wedge_opposite_kernel(
            rt, rs, opening_angle, opts.kind, pde=pn, param=pv,
        ) * ws[None, :]

    a_bb = _antidiag(
        sct[:, None] * (_wk(rt1, rs0, ws0) @ pb.fine_interp),
        sct[:, None] * (_wk(rt0, rs1, ws1) @ pb.fine_interp), True,
    )
    lu_bb = lu_factor(a_bb)
    p_in, m_in, w_in = pb.coarse_prolongation_and_moments(nc, single_panel=True)
    wm_in = m_in / w_in[:, None]
    gx, gw, _ = _dd._gauss_legendre_rule(nc)
    ro1, wo1 = ht * aspect_ratio * (0.75 - 0.25 * gx), ht * aspect_ratio * 0.25 * gw
    ro0, wo0 = ht * (0.75 + 0.25 * gx), ht * 0.25 * gw
    k_io = _antidiag(
        sct[:, None] * _wk(rt1, ro0, wo0), sct[:, None] * _wk(rt0, ro1, wo1),
    )
    k_oi = _antidiag(
        _wk(ro1, rs0, ws0) @ pb.fine_interp, _wk(ro0, rs1, ws1) @ pb.fine_interp,
    )
    doo = _antidiag(_wk(ro1, ro0, wo0), _wk(ro0, ro1, wo1), True)
    lu_star = lu_factor(np.block([[a_bb, k_io], [k_oi, doo]]))
    p_c = np.zeros((2 * nb + 2 * nc, 4 * nc), float)
    p_c[:nb, nc : 2 * nc], p_c[nb : 2 * nb, 2 * nc : 3 * nc] = p_in[:, ::-1], p_in
    p_c[2 * nb : 2 * nb + nc, :nc] = p_c[2 * nb + nc :, 3 * nc :] = np.eye(nc)
    wm_c = np.zeros((4 * nc, 2 * nb + 2 * nc), float)
    wm_c[:nc, 2 * nb : 2 * nb + nc] = wm_c[3 * nc :, 2 * nb + nc :] = np.eye(nc)
    wm_c[nc : 2 * nc, :nb], wm_c[2 * nc : 3 * nc, nb : 2 * nb] = wm_in[::-1], wm_in
    r_c = wm_c @ lu_solve(lu_star, p_c.astype(dt))
    lvls: list[_DyadicShellLevel] = []
    if opts.outer_shells > 0:
        r_c, lvls = _march_ccw_shells(
            r_c, opts.outer_shells, nc,
            _wedge_shell_cb(
                opening_angle, nc, opts.kind, aspect_ratio, pn, pv,
                float(corner_radius),
            ),
        )
    pm = _ccw_to_rcip3d_permutation(nc)
    r_o, p_o = (
        (r_c[np.ix_(pm, pm)], p_c[:, pm]) if panel_ordering == "rcip_3d"
        else (r_c, p_c)
    )
    bt = "hybrid_power_band_rcip" if opts.outer_shells > 0 else "power_band"
    return CornerBlock(
        float(opening_angle), opts.kind.lower(), bt, nc, panel_ordering,
        float(aspect_ratio), p_o, r_o, a_bb, lu_bb, pb, int(opts.outer_shells),
        lu_star, tuple(lvls) if lvls else None,
    )

def _rcip_fixed_point_ccw(r_init, u_mat, v_mat, d_oo, i1, r1, max_steps):
    rc, old, xl = r_init, 1.0, np.eye(d_oo.shape[0], dtype=float)
    for _ in range(max_steps):
        rn, xl = _rcip_step_ccw(rc, u_mat, v_mat, d_oo, i1, r1)
        diff = float(np.linalg.norm(rn - rc) / max(np.linalg.norm(rn), 1e-300))
        rc = rn
        if diff < 4e-16 or (diff < 1e-13 and diff > 0.75 * old):
            break
        old = diff
    return rc, xl

def build_dyadic_rcip_corner_operator(
    opening_angle: float, *, kind: str = "dirichlet", n_coarse: int = 16,
    n_levels: int | None = None, panel_ordering: str = "ccw",
    aspect_ratio: float = 1.0, max_fixed_point_steps: int = 400,
    pde: str = "laplace", param: float = 0.0, corner_radius: float = 1.0,
) -> CornerBlock:
    """Build a reference dyadic RCIP compressed corner operator ``R``."""
    kn = kind.lower()
    if kn not in ("dirichlet", "neumann"):
        raise ValueError(f"kind must be 'dirichlet' or 'neumann', got {kind!r}")
    _validate_ordering(panel_ordering)
    pn, pv = _g._validate_pde(pde, param)
    dt, (i1, r1) = _g._pde_dtype(pn), _rcip_prolong_restrict_1d(n_coarse)
    kin, um, vm, doo = _wedge_6panel_blocks_ccw(
        opening_angle, n_coarse, kn, aspect_ratio=aspect_ratio,
    )
    rc, lvls, fixed = np.linalg.inv(np.eye(4 * n_coarse) + kin), None, None
    ms = max_fixed_point_steps
    if pn != "laplace":
        rs, xl = _rcip_fixed_point_ccw(rc, um, vm, doo, i1, r1, ms)
        fixed = (um.astype(dt), vm.astype(dt), rs.astype(dt), xl.astype(dt))
        mp = int(n_levels) if n_levels is not None else max(
            24, math.ceil(math.log2(max(pv * float(corner_radius), 1e-6) / 1e-7)),
        )
        cb = _wedge_shell_cb(
            opening_angle, n_coarse, kn, aspect_ratio, pn, pv, float(corner_radius),
        )
        rc, lvls = _march_ccw_shells(rs.astype(dt), mp, n_coarse, cb)
    elif n_levels is not None:
        rc, lvls = _march_ccw_shells(
            rc, n_levels, n_coarse, lambda _sf: (um, vm, doo),
        )
    else:
        rc, xl = _rcip_fixed_point_ccw(rc, um, vm, doo, i1, r1, ms)
        fixed = (um, vm, rc, xl)
    pm = _ccw_to_rcip3d_permutation(n_coarse)
    ro = rc[np.ix_(pm, pm)] if panel_ordering == "rcip_3d" else rc
    return CornerBlock(
        float(opening_angle), kn, "dyadic_rcip", n_coarse, panel_ordering,
        float(aspect_ratio), None, ro, None, None, None,
        len(lvls) if lvls is not None else 0, None,
        tuple(lvls) if lvls is not None else None, fixed,
    )

def _advance_curved_shells_ccw(dom, ci, hc, r_init, n_shells, nc, kind, pde, param):
    dt = _g._pde_dtype(pde)
    inn, out = np.r_[nc : 5 * nc], np.r_[0:nc, 5 * nc : 6 * nc]

    def _blk(sf):
        pa, wa = _g._panel_points(dom, _g._star_panels(ci, hc * sf, True), nc)
        kf = _g._bie_kernel_matrix(pa, pa, kind, pde=pde, param=param) * wa[None, :]
        return (
            kf[np.ix_(inn, out)], kf[np.ix_(out, inn)],
            np.eye(2 * nc, dtype=dt) + kf[np.ix_(out, out)],
        )

    rc, lvls = _march_ccw_shells(np.asarray(r_init, dt), n_shells, nc, _blk)
    return rc, tuple(lvls)

def _build_curved_corner_operator_hybrid(dom, ci, hc, opts):
    nc, om = opts.n_coarse, float(dom.opening_angles[ci])
    pn, pv = _g._validate_pde(opts.pde, opts.param)
    ms = opts.outer_shells
    base = build_power_band_corner_operator(
        om, _pb_opts(opts, pn, pv, outer_shells=0),
        corner_radius=2.0 * hc * (2.0 ** (-ms)),
    )
    if ms == 0:
        return base
    rc, lvls = _advance_curved_shells_ccw(
        dom, ci, hc, base.compressed_inverse, ms, nc, opts.kind.lower(), pn, pv,
    )
    return CornerBlock(
        om, opts.kind.lower(), "hybrid_power_band_rcip", nc, "ccw", 1.0,
        base.prolongation, rc, base.inner_matrix, base.inner_lu,
        base.power_basis, ms, base.coupled_star_lu, lvls,
    )

def _build_compressed_corner_blocks(
    domain: _g.PolygonDomain2D, opts: CornerOptions, hc: np.ndarray,
    cr: np.ndarray, pn: str, pv: float, dt: Any,
) -> tuple[list[CornerBlock], int]:
    """Build (with straight-corner memoization) per-corner RCIP blocks."""
    kind, nc, nv = opts.kind.lower(), opts.n_coarse, domain.num_vertices
    blocks: list[CornerBlock] = []
    memo: dict[tuple[Any, ...], CornerBlock] = {}
    n_curved = 0
    for c in range(nv):
        om, hcr = float(domain.opening_angles[c]), float(cr[c])
        rk = 0.0 if pn == "laplace" else round(hcr, 11)
        if domain.curvatures[c] == 0.0 and domain.curvatures[(c - 1) % nv] == 0.0:
            km: tuple[Any, ...] = (opts.basis, round(om, 11), opts.outer_shells, rk)
            if km not in memo:
                memo[km] = (
                    build_power_band_corner_operator(om, opts, corner_radius=hcr)
                    if opts.basis == "power_band"
                    else build_dyadic_rcip_corner_operator(
                        om, kind=kind, n_coarse=nc, pde=pn, param=pv,
                        corner_radius=hcr,
                    )
                )
            blocks.append(memo[km])
        elif opts.basis == "power_band":
            n_curved += 1
            blocks.append(
                _build_curved_corner_operator_hybrid(domain, c, float(hc[c]), opts),
            )
        else:
            n_curved += 1
            mc = max(opts.outer_shells, 24)
            br = build_dyadic_rcip_corner_operator(om, kind=kind, n_coarse=nc)
            rc, lvls = _advance_curved_shells_ccw(
                domain, c, float(hc[c]), br.compressed_inverse, mc, nc,
                kind, pn, pv,
            )
            blocks.append(CornerBlock(
                om, kind, "dyadic_rcip", nc, "ccw", 1.0,
                None, rc.astype(dt, copy=False), None, None, None, mc, None, lvls,
            ))
    return blocks, max(len(memo) + n_curved, 1)
