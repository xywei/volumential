# SPDX-License-Identifier: MIT
"""High-throughput 2D/3D batched separable Sum-of-Gaussians List-1 engine."""

from __future__ import annotations

import math
import time
from functools import lru_cache
from typing import Any, Literal

import numpy as np

from volumential.fmm.fast_volume_pareto.topology import (
    SparseSweepTopology,
    _get_split_topo,
    build_uniform_sweep_topology,
)
from volumential.fmm.fast_volume_pareto.types import (
    _MAX_C_Q,
    CROSS_LEVEL_SHIFTS_POS,
    FastSOGList1Timing,
    ParetoBackend,
    ParetoKernelKind,
    _as_ro_f64,
    _i32,
    pareto_native_c_available,
)
from volumential.fmm.list1_sog_table import (
    SOGFlopReport,
    SOGKernelExpansion,
    SOGMemoryReport,
    _add_laplacian_tail_numpy,
    _apply_group_sparse_numpy,
    _cached_unit_laplace_packed_group,
    _centrosymmetric_parity_blocks,
    _compute_sog_flop_report,
    _compute_sog_memory_report,
    _gl_second_derivative_1d,
    _pack_term_group,
    _PackedTermGroup,
    _reweight_packed_group,
    _unit_laplace_sog_grid,
    _validate_kernel_and_param,
    build_1d_gaussian_mats,
    build_dmk_local_sog_expansion,
    build_sog_kernel_expansion,
)


_build_1d_gauss_mats_fast = build_1d_gaussian_mats


@lru_cache(maxsize=64)
def _build_cached_sog_expansion(
    kernel: ParetoKernelKind, param_q: float, quad_order: int, tol: float,
    cross_level_margin: bool, dim: int = 3,
) -> SOGKernelExpansion:
    """Cached SOG kernel expansion on unit box ``h = 1.0``."""
    return build_sog_kernel_expansion(
        kernel, param_q, quad_order, box_extent=1.0, tol=tol, dim=dim,
        cross_level_margin=cross_level_margin,
    )


def _build_dmk_local_sog_expansion(
    quad_order: int, sigma_over_b: float, kappa_b: float, tol: float, *,
    cross_level_margin: bool = False, dim: int = 3, kernel: str = "laplace",
) -> SOGKernelExpansion:
    """Build compact SOG expansion for DMK local residual ``G_loc``."""
    eff = "yukawa" if (kernel == "laplace" and kappa_b > 0.0) else kernel
    return build_dmk_local_sog_expansion(
        dim, quad_order, sigma_over_b, kappa_b, tol, kernel=eff,
        cross_level_margin=cross_level_margin,
    )


@lru_cache(maxsize=64)
def _build_cached_packed_sog_group(
    kernel: ParetoKernelKind, param_unit: float, quad_order: int, tol: float,
    compress_offbox_svd: bool, cross_level_margin: bool, dim: int = 3,
) -> tuple[SOGKernelExpansion, _PackedTermGroup, np.ndarray, np.ndarray]:
    """Cached unit-box SOG expansion & 1D factors with Yukawa grid reuse."""
    ue = _build_cached_sog_expansion(
        kernel, param_unit, quad_order, tol, cross_level_margin, dim=dim
    )
    if kernel in ("laplace", "yukawa"):
        bg, d2e, d2o = _cached_unit_laplace_packed_group(
            dim, quad_order, tol, compress_offbox_svd, cross_level_margin
        )
        return ue, _reweight_packed_group(bg, ue.real_weights), d2e, d2o
    ms = build_1d_gaussian_mats(quad_order, ue.real_alphas, (0.0, 1.0), 1.0, 1.0)
    grp = _pack_term_group(
        quad_order, ue.real_weights, ms[0], ms[1],
        svd_tol=0.001 * tol, compress_offbox_svd=compress_offbox_svd,
    )
    d2e, d2o = _centrosymmetric_parity_blocks(_gl_second_derivative_1d(quad_order))
    return ue, grp, d2e, d2o


def _apply_sparse_loopty_impl(
    self: Any, topology: SparseSweepTopology, f_s0: np.ndarray,
    out_s0: np.ndarray, *, out_scale: float = 1.0,
) -> None:
    """Execute 2D/3D separable real SOG List-1 sweep via Loopty Native-C."""
    from volumential.fmm._pareto_kernels import native_c_pareto_kernel

    dim, q = self.dim, self.quad_order
    nqr, n0, n1, n2 = q ** (dim - 1), topology.n_s0, topology.n_s1, topology.n_s2
    f_flat = f_s0.reshape(n0, q, nqr)
    c0, c1, c2 = self.expansion.tail_moments
    _add_laplacian_tail_numpy(
        out_s0.reshape(n0, *((q,) * dim)), f_s0.reshape(n0, *((q,) * dim)),
        (out_scale * c0, out_scale * c1, out_scale * c2),
        self._d2_e, self._d2_o, dim,
    )
    if self._loopty_sog_groups is None:
        g = self._group
        si, di = np.flatnonzero(g.off_mode == 0), np.flatnonzero(g.off_mode == 2)
        by_r: dict[int, list[int]] = {}
        for m in np.flatnonzero(g.off_mode == 1):
            by_r.setdefault(int(g.off_rank[m]), []).append(int(m))

        def _stk(flat: np.ndarray, pos: np.ndarray, r0: int, r1: int) -> np.ndarray:
            return np.stack([
                flat[int(p) : int(p) + r0 * r1].reshape(r0, r1) for p in pos
            ])

        gp = _stk(g.d_flat, g.off_d_pos[di], q, q) if di.size else None
        lrs = []
        for r in sorted(by_r):
            ms = np.asarray(by_r[r], np.int64)
            up, vp = _stk(g.u_flat, g.off_u_pos[ms], q, r), _stk(
                g.v_flat, g.off_v_pos[ms], r, q
            )
            lrs.append((
                tuple(_as_ro_f64(a) for a in (
                    g.e_blocks[ms], g.o_blocks[ms], up, vp,
                    up[:, ::-1, :], vp[:, :, ::-1],
                )),
                _as_ro_f64(g.weights[ms]),
            ))
        self._loopty_sog_groups = {
            "self": (
                (_as_ro_f64(g.e_blocks[si]), _as_ro_f64(g.o_blocks[si])),
                _as_ro_f64(g.weights[si]),
            ) if si.size else None,
            "dense": (
                tuple(_as_ro_f64(a) for a in (
                    g.e_blocks[di], g.o_blocks[di], gp, gp[:, ::-1, ::-1],
                )),
                _as_ro_f64(g.weights[di]),
            ) if gp is not None else None,
            "lowrank": lrs,
        }
    axes, ov = _get_split_topo(topology), out_s0.reshape(n0, nqr, q)

    def _run(
        kn: str, mats: tuple[np.ndarray, ...], ws: np.ndarray, *, coupled: bool
    ) -> None:
        kw = native_c_pareto_kernel(kn, "<f8", accumulate=False, parallel=(n0 >= 4))
        ka = native_c_pareto_kernel(kn, "<f8", accumulate=True, parallel=(n0 >= 4))
        s1, s2 = (n1, n2) if coupled else (n0, n0)
        t1 = np.empty((s1, nqr, q))
        t2 = np.empty((s2, nqr, q)) if dim == 3 else None
        for ii in range(int(ws.size)):
            sc = float(ws[ii]) * float(out_scale)
            if sc == 0.0:
                continue
            mi = tuple(a[ii] for a in mats)
            if coupled:
                kw(f_flat, *axes[0], *mi, t1, 1.0)
                if dim == 2:
                    ka(t1.reshape(s1, q, nqr), *axes[1], *mi, ov, sc)
                else:
                    assert t2 is not None
                    kw(t1.reshape(s1, q, nqr), *axes[1], *mi, t2, 1.0)
                    ka(t2.reshape(s2, q, nqr), *axes[2], *mi, ov, sc)
            else:
                kw(f_flat, mi[0], mi[1], t1)
                cur = t1
                if dim == 3:
                    assert t2 is not None
                    kw(t1.reshape(n0, q, nqr), mi[0], mi[1], t2)
                    cur = t2
                ka(cur.reshape(n0, q, nqr), np.ascontiguousarray(sc * mi[0]),
                   np.ascontiguousarray(sc * mi[1]), ov)

    grps = self._loopty_sog_groups
    if grps["self"] is not None:
        _run("sog_parity_rot", *grps["self"], coupled=False)
    if grps["dense"] is not None:
        _run("sog_stage_dense", *grps["dense"], coupled=True)
    for mats_lr, ws_lr in grps["lowrank"]:
        _run("sog_stage_lowrank", mats_lr, ws_lr, coupled=True)


def _apply_sog_sparse_unified(
    self: Any, topology: SparseSweepTopology, f_s0: np.ndarray,
    out_s0: np.ndarray, *, out_scale: float = 1.0, use_c: bool,
) -> None:
    """Apply real + optional complex SOG groups via Loopty-C or NumPy."""
    if topology.n_s0 == 0:
        return
    dim, q, cg = self.dim, self.quad_order, self._complex_group
    sh = (topology.n_s0, *((q,) * dim))
    if not use_c:
        f_nd = f_s0.reshape(sh)
        acc = np.zeros_like(f_nd, dtype=out_s0.dtype)
        _add_laplacian_tail_numpy(
            acc, f_nd, self.expansion.tail_moments, self._d2_e, self._d2_o, dim
        )
        for g in (self._group, cg):
            if g is not None and g.n_terms > 0:
                _apply_group_sparse_numpy(dim, q, g, topology, f_nd, acc)
        out_s0 += out_scale * acc.reshape(topology.n_s0, self.n_q)
        return
    if np.iscomplexobj(f_s0) or np.iscomplexobj(out_s0):
        fc = np.ascontiguousarray(f_s0, np.complex128)
        for part, fac in ((fc.real, 1.0), (fc.imag, 1j)):
            ob = np.zeros(fc.shape)
            _apply_sparse_loopty_impl(
                self, topology, np.ascontiguousarray(part), ob, out_scale=out_scale
            )
            out_s0 += fac * ob
        if cg is not None and cg.n_terms > 0:
            ac = np.zeros(sh, np.complex128)
            _apply_group_sparse_numpy(dim, q, cg, topology, fc.reshape(sh), ac)
            out_s0 += out_scale * ac.reshape(topology.n_s0, self.n_q)
    else:
        _apply_sparse_loopty_impl(self, topology, f_s0, out_s0, out_scale=out_scale)


def _mirror_6_cross(
    pos_mats: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror 3 positive cross-level shift matrices into 6 shifts + mask."""
    full = np.empty((6, *pos_mats.shape[1:]), dtype=pos_mats.dtype)
    full[3:6] = pos_mats
    full[2], full[1], full[0] = (
        pos_mats[0, :, ::-1, ::-1],
        pos_mats[1, :, ::-1, ::-1],
        pos_mats[2, :, ::-1, ::-1],
    )
    ma = np.max(np.abs(full), axis=(2, 3))
    thr = (1e-3 * tol) * np.maximum(np.max(ma, axis=0), 1e-30)[None]
    return np.ascontiguousarray(full), np.ascontiguousarray(
        (ma > thr).astype(np.uint8)
    )


@lru_cache(maxsize=64)
def _cached_unit_laplace_cross_tables(
    dim: int, quad_order: int, tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cache cross-level 1D tables on the shared Laplace/Yukawa alpha grid."""
    grid = _unit_laplace_sog_grid(dim, quad_order, tol, cross_level_margin=True)
    m_cf = build_1d_gaussian_mats(
        quad_order, grid.real_alphas, CROSS_LEVEL_SHIFTS_POS, 0.5, 1.0
    )
    m_fc = build_1d_gaussian_mats(
        quad_order, grid.real_alphas, CROSS_LEVEL_SHIFTS_POS, 1.0, 0.5
    )
    return (*_mirror_6_cross(m_cf, tol), *_mirror_6_cross(m_fc, tol))


def _apply_tree_same_level_sog(
    same_topos: dict[int, tuple[np.ndarray, SparseSweepTopology]],
    eng_for_lev: Any, scale_for_lev: Any, f_2d: np.ndarray, out: np.ndarray,
    n_leaves: int, backend: ParetoBackend,
) -> int:
    """Apply same-level SOG List-1 across all leaf levels and return FLOPs."""
    flops = 0
    for lev, (lids, topo) in same_topos.items():
        eng, sc = eng_for_lev(lev), scale_for_lev(lev)
        if lids.size == n_leaves:
            eng.apply_sparse_level(
                topo, f_2d, out_s0=out, out_scale=sc, backend=backend
            )
        else:
            out[lids] += eng.apply_sparse_level(
                topo, np.ascontiguousarray(f_2d[lids]), out_scale=sc, backend=backend
            )
        eng._sog_ws_cache.clear()
        flops += eng.flop_report().total_flops_per_box * int(lids.size)
    return flops


def _apply_tree_cross_group_sog(
    direction: Literal["c2f", "f2c"], grp: Any, root_extent: float,
    unit_eng: FastSOGList1Engine | None, by_level: dict[int, FastSOGList1Engine],
    f_leaves: np.ndarray, out_leaves: np.ndarray, backend: ParetoBackend,
) -> int:
    """Apply a cross-level SOG group via unit-scaled or per-level engines."""
    if grp.n_pairs == 0:
        return 0
    if unit_eng is not None:
        hc = root_extent * (0.5 ** grp.pair_coarse_level.astype(float))
        unit_eng.apply_cross_level(
            direction, grp.tgt_leaf_ids, grp.group_starts, grp.pair_src_leaf,
            grp.pair_sx, grp.pair_sy, grp.pair_sz,
            np.ascontiguousarray(hc * hc, float), f_leaves, out_leaves,
            backend=backend,
        )
        return (
            grp.n_pairs * 6 * (unit_eng.quad_order**4)
            * max(1, unit_eng.n_terms // 2)
        )
    return sum(
        by_level[int(cl)].apply_cross_level_filtered(
            direction, grp, int(cl), f_leaves, out_leaves, backend=backend
        )
        for cl in np.unique(grp.pair_coarse_level)
    )


class FastSOGList1Engine:
    """High-throughput 2D/3D batched Loopty separable SOG List-1 engine."""

    def __init__(
        self, quad_order: int, *, kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0, box_extent: float = 1.0, tol: float = 1.0e-10,
        compress_offbox_svd: bool = True, cross_level: bool = False,
        custom_expansion: SOGKernelExpansion | None = None, dim: int = 3,
    ) -> None:
        t0, q = time.perf_counter(), int(quad_order)
        if isinstance(quad_order, bool) or q < 2:
            raise ValueError(f"quad_order must be >= 2, got {quad_order!r}")
        if isinstance(dim, bool) or int(dim) not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {dim!r}")
        kind, kap, dtype = _validate_kernel_and_param(kernel, kappa)
        h, tf = float(box_extent), float(tol)
        if not (
            math.isfinite(h) and h > 0.0 and math.isfinite(tf) and 0.0 < tf < 1.0
        ):
            raise ValueError(f"Invalid box_extent={box_extent!r} or tol={tol!r}")

        self.dim, self.quad_order, self.n_q = int(dim), q, q ** int(dim)
        self.kernel, self.dtype = kind, dtype
        self.kappa, self.box_extent, self.tol = kap, h, tf
        self.compress_offbox_svd = bool(compress_offbox_svd)
        self._has_cross_margin = bool(cross_level)
        self._custom_expansion = custom_expansion is not None

        if custom_expansion is not None:
            ue = custom_expansion
            ms = build_1d_gaussian_mats(q, ue.real_alphas, (0.0, 1.0), 1.0, 1.0)
            ug = _pack_term_group(
                q, ue.real_weights, ms[0], ms[1],
                svd_tol=0.001 * tf, compress_offbox_svd=self.compress_offbox_svd,
            )
            self._d2_e, self._d2_o = _centrosymmetric_parity_blocks(
                _gl_second_derivative_1d(q)
            )
        else:
            pu = round(kap * h, 12) if kind in ("yukawa", "helmholtz") else 0.0
            ue, ug, self._d2_e, self._d2_o = _build_cached_packed_sog_group(
                kind, pu, q, tf, self.compress_offbox_svd, bool(cross_level),
                dim=self.dim,
            )

        self.unit_expansion = ue
        h2, rw = h * h, ue.real_weights.copy()
        if (
            self.dim == 2 and kind == "laplace" and h != 1.0
            and custom_expansion is None
        ):
            rw[0] -= math.log(h) / (2.0 * math.pi)
        tm = ue.tail_moments
        self.expansion = SOGKernelExpansion(
            np.ascontiguousarray(h2 * rw, float), ue.real_alphas,
            np.ascontiguousarray(h2 * ue.complex_weights, np.complex128),
            ue.complex_alphas, (h2 * tm[0], h2 * tm[1], h2 * tm[2]),
            ue.h_s, ue.t_max,
        )
        same_w = h2 == 1.0 and (self.dim == 3 or kind != "laplace")
        self._group = (
            ug if same_w else _reweight_packed_group(ug, self.expansion.real_weights)
        )
        self._complex_group: _PackedTermGroup | None = None
        if self.expansion.n_complex_terms > 0:
            mc = build_1d_gaussian_mats(
                q, self.expansion.complex_alphas, (0.0, 1.0), 1.0, 1.0, use_c=False
            )
            self._complex_group = _pack_term_group(
                q, self.expansion.complex_weights, mc[0], mc[1],
                svd_tol=0.001 * tf, compress_offbox_svd=self.compress_offbox_svd,
            )
        self._cross_tbl: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._loopty_sog_groups: dict[str, Any] | None = None
        self._sog_ws_cache: dict[
            tuple[int, int, int], tuple[np.ndarray, np.ndarray]
        ] = {}
        if cross_level:
            self._ensure_cross_level_tables()
        self.setup_time_s = time.perf_counter() - t0
        self.last_timing: FastSOGList1Timing | None = None

    def _ensure_cross_level_tables(self) -> None:
        """Build or reuse 1D cross-level Gaussian tables ``(6, M, q, q)``."""
        if "c2f" in self._cross_tbl:
            return
        q = self.quad_order
        if (
            not self._custom_expansion and self._has_cross_margin
            and self.kernel in ("laplace", "yukawa")
        ):
            m1, a1, m2, a2 = _cached_unit_laplace_cross_tables(self.dim, q, self.tol)
            self._cross_tbl["c2f"], self._cross_tbl["f2c"] = (m1, a1), (m2, a2)
            return
        for tag, st, ss in (("c2f", 0.5, 1.0), ("f2c", 1.0, 0.5)):
            for suf, aa, uc in (
                ("", self.unit_expansion.real_alphas, True),
                ("_c", self.unit_expansion.complex_alphas, False),
            ):
                if aa.size > 0 or not suf:
                    self._cross_tbl[f"{tag}{suf}"] = _mirror_6_cross(
                        build_1d_gaussian_mats(
                            q, aa, CROSS_LEVEL_SHIFTS_POS, st, ss, use_c=uc
                        ),
                        self.tol,
                    )

    @property
    def n_terms(self) -> int:
        """Total number of Gaussian terms (real + complex)."""
        cg = self._complex_group
        return self._group.n_terms + (cg.n_terms if cg is not None else 0)

    def memory_report(self) -> SOGMemoryReport:
        """Return exact storage metrics for this SOG engine vs dense tables."""
        cb = sum(
            m.nbytes for k, (m, _) in self._cross_tbl.items()
            if k in ("c2f", "f2c", "c2f_c", "f2c_c")
        )
        return _compute_sog_memory_report(
            self.dim, self.quad_order, self.dtype, self.expansion,
            self._group, self._complex_group, self._d2_e, self._d2_o, extra_bytes=cb,
        )

    def flop_report(self) -> SOGFlopReport:
        """Return exact counted real FLOPs per box for separable apply."""
        return _compute_sog_flop_report(
            self.dim, self.quad_order, self.dtype, self.expansion.tail_moments,
            self._group, self._complex_group,
        )

    def apply_sparse_level(
        self, topology: SparseSweepTopology, f_s0: np.ndarray, *,
        out_s0: np.ndarray | None = None, out_scale: float = 1.0,
        backend: ParetoBackend = "auto",
    ) -> np.ndarray:
        """Apply List-1 SOG operator on an arbitrary sparse same-level box set."""
        ina = np.asarray(f_s0)
        dt = np.result_type(ina.dtype, self.dtype)
        fc, esh = np.ascontiguousarray(ina, dt), (topology.n_s0, self.n_q)
        if fc.shape != esh:
            raise ValueError(f"Expected f_s0 {esh}, got {fc.shape}")
        oa = np.zeros(esh, dt) if out_s0 is None else out_s0
        if oa.shape != esh:
            raise ValueError(f"Expected out_s0 {esh}, got {oa.shape}")
        if topology.n_s0 == 0:
            return oa
        use_c = (
            backend in ("auto", "c") and self.quad_order <= _MAX_C_Q
            and pareto_native_c_available()
        )
        if backend == "c" and not use_c:
            raise RuntimeError("Compiled Loopty Pareto backend unavailable")
        t0 = time.perf_counter()
        _apply_sog_sparse_unified(
            self, topology, fc, oa, out_scale=out_scale, use_c=use_c
        )
        dt_s = time.perf_counter() - t0
        flops = self.flop_report().total_flops_per_box * topology.n_s0
        self.last_timing = FastSOGList1Timing(
            self.setup_time_s, dt_s, flops,
            (flops / max(dt_s, 1e-12)) * 1e-9, "c" if use_c else "numpy",
        )
        return oa

    def apply_sparse(
        self, f_s0: np.ndarray, topology: SparseSweepTopology, *,
        out_s0: np.ndarray | None = None, out_scale: float = 1.0,
        backend: ParetoBackend = "auto",
    ) -> np.ndarray:
        """Convenience alias for :meth:`apply_sparse_level`."""
        return self.apply_sparse_level(
            topology, f_s0, out_s0=out_s0, out_scale=out_scale, backend=backend
        )

    def apply_grid(
        self, f_grid: np.ndarray, *, periodic: bool = False,
        backend: ParetoBackend = "auto",
    ) -> np.ndarray:
        """Apply the List-1 operator on a uniform 2D or 3D grid."""
        arr = np.asarray(f_grid)
        if arr.ndim != self.dim + 1 or arr.shape[self.dim] != self.n_q:
            raise ValueError(f"Expected trailing {self.n_q}, got {arr.shape}")
        gs = arr.shape[: self.dim]
        topo = build_uniform_sweep_topology(*gs, periodic=periodic)
        res = self.apply_sparse_level(
            topo, arr.reshape(int(np.prod(gs)), self.n_q), backend=backend
        )
        return res.reshape(*gs, self.n_q)

    def apply_cross_level(
        self, direction: Literal["c2f", "f2c"], tgt_leaf_ids: np.ndarray,
        group_starts: np.ndarray, pair_src_leaf: np.ndarray,
        pair_sx: np.ndarray, pair_sy: np.ndarray, pair_sz: np.ndarray,
        pair_scale: np.ndarray, f_leaves: np.ndarray, out_leaves: np.ndarray,
        *, backend: ParetoBackend = "auto",
    ) -> None:
        """Accumulate 2D/3D cross-level ``Delta ell = +/-1`` SOG pairs."""
        ng = int(tgt_leaf_ids.size)
        if ng == 0 or self.n_terms == 0:
            return
        self._ensure_cross_level_tables()
        mats, act = self._cross_tbl[direction]
        q = self.quad_order
        is_c = np.iscomplexobj(f_leaves) or np.iscomplexobj(out_leaves)
        if (
            self.dim == 3 and not is_c and backend in ("auto", "c")
            and q <= _MAX_C_Q and pareto_native_c_available()
        ):
            from loopty import Rows

            from volumential.fmm._pareto_kernels import native_c_pareto_kernel

            nlv, gs = int(f_leaves.shape[0]), _i32(group_starts)
            rows = [
                Rows(_i32(a), offsets=gs)
                for a in (pair_src_leaf, pair_sx, pair_sy, pair_sz)
            ]
            native_c_pareto_kernel("sog_cross_level", "<f8", parallel=True)(
                _i32(tgt_leaf_ids), *rows,
                Rows(np.ascontiguousarray(pair_scale, float), offsets=gs),
                self.unit_expansion.real_weights, mats, act,
                f_leaves.reshape(nlv, q, q, q), out_leaves.reshape(nlv, q, q, q),
            )
            return

        need_log2d = (
            self.dim == 2 and self.kernel == "laplace"
            and not self._custom_expansion
            and self.unit_expansion.real_alphas.size > 0
            and float(self.unit_expansion.real_alphas[0]) == 0.0
        )

        def _rnp(
            wa: np.ndarray, ma: np.ndarray, aa: np.ndarray, *, is_real: bool
        ) -> None:
            qsh = (q,) * self.dim
            for g in range(ng):
                ob = out_leaves[int(tgt_leaf_ids[g])].reshape(*qsh)
                for ip in range(int(group_starts[g]), int(group_starts[g + 1])):
                    sx, sy = int(pair_sx[ip]), int(pair_sy[ip])
                    sz = int(pair_sz[ip]) if self.dim == 3 else 0
                    fb = f_leaves[int(pair_src_leaf[ip])].reshape(*qsh)
                    sc = float(pair_scale[ip])
                    log_c = (
                        -math.log(math.sqrt(sc)) / (2.0 * math.pi)
                        if (is_real and need_log2d and sc > 0.0 and sc != 1.0)
                        else 0.0
                    )
                    for m in range(int(wa.size)):
                        wm = wa[m] + (log_c if m == 0 else 0.0)
                        if wm == 0.0 or not (aa[sx, m] and aa[sy, m]):
                            continue
                        if self.dim == 2:
                            ob += (sc * wm) * ((ma[sx, m] @ fb) @ ma[sy, m].T)
                        elif aa[sz, m]:
                            ob += (sc * wm) * np.einsum(
                                "ai,bj,ck,ijk->abc", ma[sx, m], ma[sy, m],
                                ma[sz, m], fb, optimize=True,
                            )

        _rnp(self.unit_expansion.real_weights, mats, act, is_real=True)
        ct = self._cross_tbl.get(f"{direction}_c")
        if ct is not None:
            _rnp(self.unit_expansion.complex_weights, ct[0], ct[1], is_real=False)

    def apply_cross_level_filtered(
        self, direction: Literal["c2f", "f2c"], grp: Any, coarse_level: int,
        f_leaves: np.ndarray, out_leaves: np.ndarray, *,
        backend: ParetoBackend = "auto",
    ) -> int:
        """Filter *grp* to *coarse_level* and apply 1D separable cross-level SOG."""
        mask = grp.pair_coarse_level == coarse_level
        nsel = int(np.sum(mask))
        if nsel == 0:
            return 0
        cs = np.zeros(mask.size + 1, np.int32)
        np.cumsum(mask, dtype=np.int32, out=cs[1:])
        cnts = cs[grp.group_starts[1:]] - cs[grp.group_starts[:-1]]
        kg = cnts > 0
        sts = np.zeros(int(np.sum(kg)) + 1, np.int32)
        np.cumsum(cnts[kg], out=sts[1:])
        self.apply_cross_level(
            direction, _i32(grp.tgt_leaf_ids[kg]), sts,
            _i32(grp.pair_src_leaf[mask]), _i32(grp.pair_sx[mask]),
            _i32(grp.pair_sy[mask]), _i32(grp.pair_sz[mask]),
            np.full(nsel, self.box_extent**2, float),
            f_leaves, out_leaves, backend=backend,
        )
        return (
            nsel * 2 * self.dim * (self.quad_order ** (self.dim + 1))
            * max(1, self.n_terms // 2)
        )
