# SPDX-License-Identifier: MIT
"""Verified Loopty ``StageBundle`` compiler and facade for Fast BBQ."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle, StageSpec
from loopty.ir.lir_schedule import DisjointWriteContract
from scipy import special as sp_special

from volumential.fmm._bbq_aot_helpers import (
    _quad_kernels as _qk,
    _sh_kernels as _sk,
)
from volumential.fmm._bie_common.dispatch import (
    DEFAULT_EXTRA_CFLAGS,
    as_f64 as _f,
    as_i32 as _i,
    as_i64 as _i6,
    as_rc as _r,
    thread_scope,
)
from volumential.fmm._bie_common.quadrature import lagrange_tables_padded
from volumential.fmm._bie_common.special_lir import MAX_ORDER_P2, build_sh_tables


_A = np.ndarray
_L = tuple[int, float, float | complex, float | complex]


def _st(base: str, is_c: bool) -> str:
    return f"{base}_{'c128' if is_c else 'f64'}"


def _scale_ell(o: int, kc: int, p: float, rad: float, *, outgoing: bool) -> _A:
    sc, pv, rv = np.ones(MAX_ORDER_P2, np.float64), float(p), float(rad)
    if kc == 1:
        v = sp_special.spherical_in(np.arange(o + 1, dtype=np.int64), pv * rv)
        sc[: o + 1] = (2 * pv / math.pi) * v if outgoing else np.maximum(v, 1e-300)
    elif kc == 2:
        df, pz, zr = 1.0, 1.0, pv * rv
        for ell in range(o + 1):
            if ell > 0:
                df, pz = df * float(2 * ell + 1), pz * zr
            sc[ell] = pv * (pz / df) if outgoing else max(pz / df, 1e-300)
    return sc


def _src(
    src6: tuple[_A, ...], sw: _A, is_c: bool, *, sw_real: bool = False
) -> tuple[_A, ...]:
    sx2 = _f(src6[0])
    sh = sx2.shape
    sw2 = (_f(sw) if sw_real else _r(sw, is_c)).reshape(sh)
    return (sx2, *(_f(a).reshape(sh) for a in src6[1:]), sw2)


def _layer(ly: _L, is_c: bool, g_only: bool = False) -> tuple[Any, ...]:
    kc, p, bdl, gsl = ly
    cb, cg = complex(bdl), complex(gsl)
    base = (
        2 if is_c else int(kc), float(p), cb if is_c else float(cb.real),
        cg if is_c else float(cg.real), 1 if abs(cb) > 0.0 else 0,
    )
    return base if g_only else (*base, 1 if abs(cg) > 0.0 else 0)


class BBQAOTHelpers:
    """Unified dtype-polymorphic Loopty ``StageBundle`` facade for Fast BBQ."""

    def __init__(self, bundle: Any, *, openmp: bool) -> None:
        self.bundle = self.sh = self.quad = bundle
        self.openmp, self._sh_t = bool(openmp), build_sh_tables()

    def _run(self, stage: str, nt: int, *args: Any) -> None:
        with thread_scope(nt):
            self.bundle[stage](*args)

    def _eval_phi(
        self, oi: int, kce: int, p: float, rad: float, ur: int, osc: _A,
        cd2: _A, gs2: _A, is_c: bool, phi: _A,
    ) -> None:
        self.bundle[_st("octree_m2l_eval_phi", is_c)](
            oi, kce, float(p), float(rad), int(ur) if is_c else 0,
            osc, cd2, gs2, *self._sh_t, phi,
        )

    def eval_reg_basis_balls(
        self, o: int, kc: int, p: float, c: _A, r: _A,
        pts3: tuple[_A, _A, _A], out: _A, nt: int = 0,
    ) -> None:
        """Evaluate regular ball basis matrices for all balls."""
        c2, oi = _f(c).reshape(-1, 3), int(o)
        nb = c2.shape[0]
        if nb <= 0:
            return
        px = _f(pts3[0]).reshape(nb, -1)
        mb = px.shape[1]
        if mb > 0:
            self._run(
                "eval_reg_basis_balls_f64", nt, oi, int(kc), float(p), c2,
                _f(r).reshape(nb), px, _f(pts3[1]).reshape(nb, mb),
                _f(pts3[2]).reshape(nb, mb), *self._sh_t,
                out.reshape(nb, mb, (oi + 1) ** 2),
            )

    def p2l_surface(
        self, o: int, ly: _L, c: _A, r: _A, ptr: _A, sp: _A,
        src6: tuple[_A, ...], sw: _A, loc: _A, nt: int = 0,
    ) -> None:
        """Accumulate surface P2L local expansions for all balls."""
        c2, oi, sp1 = _f(c).reshape(-1, 3), int(o), _i(sp).ravel()
        nb = c2.shape[0]
        if nb <= 0 or sp1.size == 0:
            return
        is_c = bool(np.iscomplexobj(loc))
        self._run(
            _st("p2l_surface", is_c), nt, oi, *_layer(ly, is_c, True), c2,
            _f(r).reshape(nb), _i(ptr).reshape(nb + 1), sp1,
            *_src(src6, sw, is_c), *self._sh_t, loc.reshape(nb, (oi + 1) ** 2),
        )

    def octree_p2m(
        self, o: int, ly: _L, bc: _A, rad: float, ptr: _A, bp: _A,
        src6: tuple[_A, ...], sw: _A, out: _A, nt: int = 0,
    ) -> None:
        """Form real or complex octree box multipole expansions."""
        bc2, oi, bp1 = _f(bc).reshape(-1, 3), int(o), _i(bp).ravel()
        nb, nm = bc2.shape[0], (oi + 1) ** 2
        if nb <= 0:
            return
        if bp1.size == 0:
            out.reshape(nb, nm).fill(0.0)
            return
        is_c = bool(np.iscomplexobj(out))
        kce = 2 if is_c else int(ly[0])
        self._run(
            _st("octree_p2m_sh", is_c), nt, oi, *_layer(ly, is_c, True), bc2,
            float(rad), _scale_ell(oi, kce, ly[1], rad, outgoing=False),
            _i(ptr).reshape(nb + 1), bp1, *_src(src6, sw, is_c),
            *self._sh_t, out.reshape(nb, nm),
        )

    def octree_m2l_target_grouped(
        self, o: int, kc: int, p: float, rad: float, cd: _A, gs: _A, tp: _A,
        ps: _A, pg: _A, mi: _A, pm: _A, lo: _A, *, use_robin: int = 0,
        n_threads: int = 0,
    ) -> int:
        """Apply real or complex target-grouped octree M2L translations."""
        ps1, tp1 = _i(ps).ravel(), _i(tp).ravel()
        cd2, gs2 = _f(cd).reshape(-1, 3), _f(gs).reshape(-1, 3)
        ntb, ng, nc, oi = tp1.size - 1, gs2.shape[0], cd2.shape[0], int(o)
        if ntb <= 0 or ng <= 0 or nc <= 0 or ps1.size == 0:
            return 0
        is_c, nm = bool(np.iscomplexobj(lo)), (oi + 1) ** 2
        kce = 2 if is_c else int(kc)
        osc = _scale_ell(oi, kce, p, rad, outgoing=True)
        phi = np.empty((ng, nc, nm), dtype=lo.dtype)
        with thread_scope(n_threads):
            self._eval_phi(oi, kce, p, rad, use_robin, osc, cd2, gs2, is_c, phi)
            self.bundle[_st("octree_m2l_apply_phi", is_c)](
                tp1, ps1, _i(pg).reshape(ps1.shape), phi,
                _r(mi, is_c).reshape(-1, nm),
                _r(pm, is_c).reshape(nm, nc), lo.reshape(ntb, nm),
            )
        return 0

    def octree_m2l_build_mats(
        self, o: int, kc: int, p: float, rad: float, cd: _A, gs: _A, pm: _A,
        tout: _A, *, use_robin: int = 0, n_threads: int = 0,
    ) -> int:
        """Build precomputed real or complex M2L matrices ``T = P @ Phi``."""
        cd2, gs2 = _f(cd).reshape(-1, 3), _f(gs).reshape(-1, 3)
        ng, nc, oi = gs2.shape[0], cd2.shape[0], int(o)
        if ng <= 0 or nc <= 0:
            return 0
        is_c, nm = bool(np.iscomplexobj(tout)), (oi + 1) ** 2
        kce = 2 if is_c else int(kc)
        osc = _scale_ell(oi, kce, p, rad, outgoing=True)
        proj, to3 = _r(pm, is_c).reshape(nm, nc), tout.reshape(ng, nm, nm)
        chk = max(1, min(ng, (16 << 20) // max(1, nc * nm * (16 if is_c else 8))))
        with thread_scope(n_threads):
            for g0 in range(0, ng, chk):
                g1 = min(ng, g0 + chk)
                phi = np.empty((g1 - g0, nc, nm), dtype=to3.dtype)
                self._eval_phi(
                    oi, kce, p, rad, use_robin, osc, cd2,
                    np.ascontiguousarray(gs2[g0:g1]), is_c, phi,
                )
                np.matmul(proj[None], phi, out=to3[g0:g1])
        return 0

    def build_p2l_transfers(
        self, ly: _L, pt: _A, ps: _A, po: _A, poff: _A, bc: _A, br: _A,
        src6: tuple[_A, ...], sw: _A, td: _A, nt: int = 0,
    ) -> None:
        """Assemble factored per-pair P2L transfer matrices."""
        pt1 = _i(pt).ravel()
        np_i = pt1.size
        if np_i <= 0 or td.size == 0:
            return
        is_c, bc2 = bool(np.iscomplexobj(td)), _f(bc).reshape(-1, 3)
        self._run(
            _st("build_p2l_transfers", is_c), nt, *_layer(ly, is_c, True), pt1,
            _i(ps).reshape(np_i), _i(po).reshape(np_i), _i6(poff).reshape(np_i),
            bc2, _f(br).reshape(bc2.shape[0]),
            *_src(src6, sw, is_c, sw_real=True), *self._sh_t, td.ravel(),
        )

    def target_specific_addthm(
        self, o: int, ly: _L, tgt3: tuple[_A, ...], ctr3: tuple[_A, ...],
        ptr: _A, pidx: _A, src6: tuple[_A, ...], sw: _A, out: _A,
        ke: _A | None = None, nt: int = 0,
    ) -> None:
        """Evaluate real or complex ``O(p)`` addition-theorem BBQ."""
        tx1, pi1 = _f(tgt3[0]).ravel(), _i(pidx).ravel()
        n = tx1.size
        if n <= 0 or pi1.size == 0:
            return
        is_c, sx2 = bool(np.iscomplexobj(out)), _f(src6[0])
        pp = _i(ptr).reshape(n + 1)
        self._run(
            _st("target_specific_addthm", is_c), nt, int(o), *_layer(ly, is_c),
            tx1, *(_f(a).reshape(n) for a in (*tgt3[1:], *ctr3)), pp, pi1,
            *_src(src6, sw, is_c), out.reshape(n),
        )
        if ke is not None:
            ke[0] += int(np.sum(np.maximum(pp[1:] - pp[:-1], 0))) * sx2.shape[1]

    def closest_point_pairs(
        self, q: int, ni: int, gx: _A, bw: _A, pt: _A, ps: _A, pn: _A,
        outs4: tuple[_A, ...], nt: int = 0,
    ) -> None:
        """Compute closest points and relative distances for panel pairs."""
        pt1, qi = _i(pt).ravel(), int(q)
        np_i, nb = pt1.size, qi * qi
        if np_i <= 0 or qi <= 0:
            return
        self._run(
            "closest_point_pairs_f64", nt, qi, int(ni),
            *lagrange_tables_padded(qi, gx, bw, max_q=_qk.MAX_Q), pt1,
            _i(ps).reshape(np_i), _f(pn).reshape(-1, nb, 3),
            *(a.reshape(np_i, nb) for a in outs4),
        )

    def _self_run(
        self, st: str, q: int, ly: _L, tbl: Any, pn: _A, is_c: bool, nt: int,
        *tail: _A,
    ) -> None:
        qi, nti = int(q), int(tbl.n_tris)
        pan3 = _f(pn).reshape(-1, qi * qi, 3)
        if pan3.shape[0] <= 0 or qi <= 0 or nti <= 0:
            return
        self._run(
            _st(st, is_c), nt, qi, *_layer(ly, is_c),
            *(
                _i(a).reshape(nti)
                for a in (
                    tbl.tri_tgt_node, tbl.tri_is_u_perp, tbl.tri_n_rad, tbl.tri_n_psi
                )
            ),
            *(
                _i6(a).reshape(nti)
                for a in (tbl.tri_lp_off, tbl.tri_lpar_off, tbl.tri_w_off)
            ),
            *(
                _f(a).ravel()
                for a in (
                    tbl.all_l_perp, tbl.all_d_perp, tbl.all_l_par, tbl.all_d_par,
                    tbl.all_w_tri,
                )
            ),
            pan3, *tail,
        )

    def self_apply(
        self, q: int, ly: _L, tbl: Any, pn: _A, dens: _A, out: _A, nt: int = 0
    ) -> None:
        """Apply real or complex polar-triangle self-interaction quadrature."""
        is_c, nb = bool(np.iscomplexobj(out)), int(q) ** 2
        np_i = _f(pn).size // max(1, nb * 3)
        self._self_run(
            "self_apply", q, ly, tbl, pn, is_c, nt,
            _r(dens, is_c).reshape(np_i, nb), out.reshape(np_i, nb),
        )

    def build_self_blocks(
        self, q: int, ly: _L, tbl: Any, pn: _A, sb: _A, nt: int = 0
    ) -> None:
        """Assemble real or complex dense polar-triangle self blocks."""
        is_c, nb = bool(np.iscomplexobj(sb)), int(q) ** 2
        np_i = _f(pn).size // max(1, nb * 3)
        self._self_run(
            "build_self_blocks", q, ly, tbl, pn, is_c, nt,
            sb.reshape(np_i, nb, nb),
        )

    def touching_sinh_apply(
        self, q: int, ns: int, spw: float, ly: _L, gx: _A, bw: _A, gn: _A,
        gw: _A, csr6: tuple[_A, ...], pn: _A, dens: _A, out: _A,
        ke: _A | None = None, nt: int = 0,
    ) -> None:
        """Apply real or complex separable sinh-graded touching quadrature."""
        ptr, tl, sp, u0, v0, dl = csr6
        qi, tl1, pan3 = int(q), _i(tl).ravel(), _f(pn).reshape(-1, int(q) ** 2, 3)
        np_i, nb = pan3.shape[0], qi * qi
        if np_i <= 0 or qi <= 0 or tl1.size == 0:
            return
        is_c, gln = bool(np.iscomplexobj(out)), _f(gn).ravel()
        kp = np.zeros(np_i, np.int64)
        self._run(
            _st("touching_sinh_apply", is_c), nt, qi, int(ns), float(spw),
            *_layer(ly, is_c), *lagrange_tables_padded(qi, gx, bw, max_q=_qk.MAX_Q),
            gln, _f(gw).reshape(gln.shape), _i(ptr).reshape(np_i + 1), tl1,
            _i(sp).reshape(tl1.shape),
            *(_f(a).reshape(tl1.shape) for a in (u0, v0, dl)),
            pan3, _r(dens, is_c).reshape(np_i, nb), out.reshape(np_i, nb), kp,
        )
        if ke is not None:
            ke[0] += int(np.sum(kp))

    def build_pair_blocks(
        self, q: int, qm: int, ns: int, spw: float, ds: float, dm: float,
        ly: _L, gx: _A, bw: _A, gn: _A, gw: _A, pair5: tuple[_A, ...],
        surf3: tuple[_A, ...], mid4: tuple[_A, ...], out: _A, nt: int = 0,
    ) -> None:
        """Assemble real or complex 3-regime near-pair interaction blocks."""
        pt, ps, pu, pv, pd = pair5
        pn, pnrm, pw = surf3
        mn, mnrm, mw, ml = mid4
        pt1, qi, qmi = _i(pt).ravel(), int(q), int(qm)
        np_i, nb, mm = pt1.size, qi * qi, qmi * qmi
        if np_i <= 0 or qi <= 0:
            return
        is_c, gln = bool(np.iscomplexobj(out)), _f(gn).ravel()
        pan3 = _f(pn).reshape(-1, nb, 3)
        npan, mlp = pan3.shape[0], np.zeros((qmi, _qk.MAX_Q), np.float64)
        mlp[:, :qi] = _f(ml).reshape(qmi, qi)
        self._run(
            _st("build_pair_blocks", is_c), nt, qi, qmi, int(ns), float(spw),
            float(ds), float(dm), *_layer(ly, is_c),
            *lagrange_tables_padded(qi, gx, bw, max_q=_qk.MAX_Q), gln,
            _f(gw).reshape(gln.shape), pt1, _i(ps).reshape(np_i),
            *(_f(a).reshape(np_i, nb) for a in (pu, pv, pd)), pan3,
            _f(pnrm).reshape(npan, nb, 3), _f(pw).reshape(npan, nb),
            _f(mn).reshape(npan, mm, 3), _f(mnrm).reshape(npan, mm, 3),
            _f(mw).reshape(npan, mm), mlp, out.reshape(np_i, nb, nb),
        )

    def rrqr_compress_blocks(
        self, mk: int, tol: float, dc: _A, rn: _A, blks: _A, rks: _A,
        ou: _A, ov: _A, nt: int = 0,
    ) -> None:
        """Compress real or complex near-pair blocks via column-pivoted RRQR."""
        is_c = bool(np.iscomplexobj(blks))
        b3 = _r(blks, is_c)
        nbi, nbi2, mki = b3.shape[0], b3.shape[1], int(mk)
        if nbi <= 0:
            return
        if mki <= 0 or nbi2 <= 0:
            rks.reshape(nbi).fill(-1)
            return
        self._run(
            _st("rrqr_compress_blocks", is_c), nt, float(tol), _i(dc).reshape(nbi),
            _f(rn).reshape(nbi), b3.reshape(nbi, nbi2, nbi2), rks.reshape(nbi),
            ou.reshape(nbi, nbi2 * mki), ov.reshape(nbi, nbi2 * mki), mki,
        )


def _make_bbq_stage_bundle() -> StageBundle:
    p2l_c = DisjointWriteContract(
        loop_var="p", buffers=("t_data",),
        statement="pair_t_off prefix sums partition t_data into disjoint ranges",
    )
    stages: dict[str, Any] = {
        "eval_reg_basis_balls_f64": StageSpec(
            _sk.bbq_eval_reg_basis_balls_kernel,
            schedules={"c": lambda k: Schedule(k).parallelize_disjoint("b")},
        ),
        "closest_point_pairs_f64": StageSpec(
            _qk.bbq_closest_point_pairs_kernel,
            schedules={
                "c": lambda k: (
                    Schedule(k).parallelize_disjoint("p")
                    .schedule_dynamic("p", policy="dynamic", chunk=8)
                ),
            },
        ),
    }
    sq = _qk.bbq_self_quad_kernel
    specs: tuple[tuple[str, Any, bool, str, int, Any], ...] = (
        ("p2l_surface", _sk.bbq_p2l_surface_kernel, True, "b", 4, None),
        ("octree_p2m_sh", _sk.octree_p2m_sh_kernel, False, "b", 2, None),
        ("octree_m2l_eval_phi", _sk.octree_m2l_eval_phi_kernel, True, "g", 0, None),
        (
            "octree_m2l_apply_phi",
            _sk.octree_m2l_apply_phi_kernel, False, "b", 2, None,
        ),
        (
            "build_p2l_transfers",
            _sk.bbq_build_p2l_transfers_kernel, True, "p", 4, p2l_c,
        ),
        (
            "target_specific_addthm",
            _sk.bbq_target_specific_addthm_kernel, True, "t", 16, None,
        ),
        (
            "self_apply",
            sq.specialize(
                build_blocks=False, density=True, out=True, self_blocks=None
            ),
            True, "p", 0, None,
        ),
        (
            "build_self_blocks",
            sq.specialize(
                build_blocks=True, density=None, out=None, self_blocks=True
            ),
            True, "p", 0, None,
        ),
        (
            "touching_sinh_apply",
            _qk.bbq_touching_sinh_apply_kernel, True, "i", 2, None,
        ),
        ("build_pair_blocks", _qk.bbq_build_pair_blocks_kernel, True, "p", 4, None),
        (
            "rrqr_compress_blocks",
            _qk.bbq_rrqr_compress_blocks_kernel, False, "p", 4, None,
        ),
    )

    def _sched_fn(pl: str, ch: int, ct: Any) -> Any:
        def _build(k: Any) -> Schedule:
            sc = (
                Schedule(k).parallelize_disjoint(pl, contract=ct)
                if ct is not None else Schedule(k).parallelize_disjoint(pl)
            )
            return (
                sc.schedule_dynamic(pl, policy="dynamic", chunk=ch)
                if ch > 0 else sc
            )
        return _build

    for dt, is_c in ((np.float64, False), (np.complex128, True)):
        for pfx, knl, hic, pl, ch, ct in specs:
            sp = knl.specialize(T_RC=dt, **({"is_complex": is_c} if hic else {}))
            stages[_st(pfx, is_c)] = StageSpec(
                sp, schedules={"c": _sched_fn(pl, ch, ct)}
            )
    return StageBundle.from_specs(
        stages, name="volumential_bbq_helpers_v026", compose_inner_contracts=True,
        max_cache_entries=4,
    )


_BBQ_STAGE_BUNDLE: StageBundle = _make_bbq_stage_bundle()


@lru_cache(maxsize=1)
def load_bbq_aot_helpers() -> BBQAOTHelpers | None:
    """Load (or compile once into disk cache) the Loopty Fast BBQ helpers."""
    for omp, nat in ((True, True), (False, True), (False, False)):
        try:
            compiled = _BBQ_STAGE_BUNDLE.for_target(
                "c", openmp=omp, opt_level=3, native=nat,
                extra_flags=DEFAULT_EXTRA_CFLAGS, cache=True,
            )
            return BBQAOTHelpers(compiled, openmp=omp)
        except Exception:
            continue
    return None


def bbq_aot_helpers_available() -> bool:
    """Return ``True`` when the compiled Loopty BBQ StageBundle is ready."""
    return load_bbq_aot_helpers() is not None


def bbq_aot_helpers_info() -> dict[str, Any]:
    """Return sanitized metadata for the active Loopty BBQ backend."""
    h = load_bbq_aot_helpers()
    return {
        "available": h is not None, "backend": "loopty_stage_bundle",
        "compiler": "loopty_stage_bundle" if h is not None else None,
        "openmp": bool(h.openmp) if h is not None else False,
        "flags": list(DEFAULT_EXTRA_CFLAGS) if h is not None else [],
    }


__all__ = [
    "BBQAOTHelpers", "bbq_aot_helpers_available",
    "bbq_aot_helpers_info", "load_bbq_aot_helpers",
]
