# SPDX-License-Identifier: MIT
"""3D Dual-Space Multilevel Kernel-Splitting volume solver (FastNativeBoxDMK)."""

from __future__ import annotations

import math
import time
from functools import lru_cache
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf, erfc, erfcinv, erfcx

from volumential.fmm.fast_volume_pareto.list1_engine import (
    FastSOGList1Engine,
    _apply_tree_cross_group_sog,
    _apply_tree_same_level_sog,
    _build_dmk_local_sog_expansion,
)
from volumential.fmm.fast_volume_pareto.octree import (
    CrossLevelPairGroup,
    VolumeOctree3D,
)
from volumential.fmm.fast_volume_pareto.topology import (
    SparseSweepTopology,
    _get_split_topo,
)
from volumential.fmm.fast_volume_pareto.types import (
    ParetoBackend,
    ParetoKernelKind,
    ParetoVolumeTiming,
    _f64,
    _i32,
    _read_vmhwm_mb,
    _reshape_leaf_input,
    pareto_native_c_available,
)
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


_SQRT2, _INV_PI = math.sqrt(2.0), 1.0 / math.pi
_GL32_X, _GL32_W = leggauss(32)


class _ParetoDMKLevelSpec(NamedTuple):
    """Per-level 3D plane-wave discretization spec for :class:`FastNativeBoxDMK`."""

    level: int
    box_extent: float
    sigma_fine: float
    sigma_coarse: float
    n_pw: int
    h_pw: float
    k_max: float
    k_1d: np.ndarray


class _ParetoDMKPlanSpec(NamedTuple):
    """Multilevel 3D DMK kernel-splitting and plane-wave plan."""

    root_extent: float
    nlevels: int
    eps: float
    sigma_root: float
    root_level: _ParetoDMKLevelSpec
    diff_levels: tuple[_ParetoDMKLevelSpec, ...]


def _pareto_root_window_params(
    sig: float, r_trunc: float
) -> tuple[float, float, float]:
    """Return ``(r_mid, s_win, r_support)`` for the smooth 3D root taper."""
    bw = min(max(r_trunc / (math.sqrt(3.0) * sig) + 0.5, 6.0), 9.0)
    r_mid = r_trunc + bw * sig
    return r_mid, sig, r_mid + bw * sig


def _make_trap_grid(
    h_pw: float, k_target: float
) -> tuple[int, float, float, np.ndarray]:
    """Construct symmetric odd 1D trapezoidal Fourier grid."""
    nh = max(1, math.ceil(k_target / h_pw))
    return (
        2 * nh + 1, h_pw, float(nh * h_pw),
        np.arange(-nh, nh + 1, dtype=np.float64) * h_pw,
    )


def _pareto_select_dmk_plan(
    root_extent: float, nlevels: int, eps: float
) -> _ParetoDMKPlanSpec:
    """Select 3D scalar DMK splitting scales and Fourier plane-wave grids."""
    l_r, eps_f = float(root_extent), float(eps)
    beta_x = _SQRT2 * float(erfcinv(0.2 * eps_f))
    beta_k = max(beta_x, 2.0)
    for _ in range(6):
        arg = (2.0 / (3.0 * beta_k * beta_k)) / (0.1 * eps_f)
        beta_k = math.sqrt(2.0 * math.log(max(arg, math.e)))
    sig_r = l_r / beta_x
    _, _, r_supp = _pareto_root_window_params(sig_r, math.sqrt(3.0) * l_r)
    h_r = (2.0 * math.pi) / (l_r + r_supp)
    root_s = _ParetoDMKLevelSpec(
        -1, l_r, sig_r, math.inf, *_make_trap_grid(h_r, beta_k / sig_r)
    )
    diffs = tuple(
        _ParetoDMKLevelSpec(
            lv, bl := l_r * (0.5**lv), sf := 0.5 * (sc := sig_r * (0.5**lv)), sc,
            *_make_trap_grid((2.0 * math.pi) / (3.0 * bl), beta_k / sf),
        )
        for lv in range(int(nlevels))
    )
    return _ParetoDMKPlanSpec(l_r, int(nlevels), eps_f, sig_r, root_s, diffs)


def _eval_pareto_diff_fourier_3d(
    kernel: ParetoKernelKind, kappa: float,
    k_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    sigma_fine: float, sigma_coarse: float,
) -> np.ndarray:
    """Evaluate 3D Laplace/Yukawa DMK difference Fourier symbol."""
    k2 = k_grid[0] ** 2 + k_grid[1] ** 2 + k_grid[2] ** 2
    sf2, sc2 = 0.5 * sigma_fine * sigma_fine, 0.5 * sigma_coarse * sigma_coarse
    if kernel == "laplace":
        ef, ds = np.exp(-sf2 * k2), sc2 - sf2
        arg = ds * k2
        sm, out = arg < 1e-4, np.empty_like(k2)
        if np.any(sm):
            a = arg[sm]
            out[sm] = ef[sm] * ds * (1.0 - 0.5 * a + a * a / 6.0 - a**3 / 24.0)
        if np.any(~sm):
            out[~sm] = (ef[~sm] - np.exp(-sc2 * k2[~sm])) / k2[~sm]
        return out
    l2 = float(kappa) ** 2
    return (np.exp(-sf2 * (k2 + l2)) - np.exp(-sc2 * (k2 + l2))) / (k2 + l2)


@lru_cache(maxsize=64)
def _cached_root_radial_quad_3d(
    kernel: str, kappa: float, sig: float, rt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Cached 3D smooth-windowed root radial nodes and weights."""
    r_mid, s_w, r_sup = _pareto_root_window_params(sig, rt)
    n_p = max(16, math.ceil(r_sup / max(0.35 * sig, 0.05 * rt)))
    ed = np.linspace(0.0, r_sup, n_p + 1)
    md, hl = 0.5 * (ed[:-1] + ed[1:]), 0.5 * (ed[1:] - ed[:-1])
    r = (md[:, None] + hl[:, None] * _GL32_X[None]).ravel()
    w = (hl[:, None] * _GL32_W[None]).ravel()
    inv_sw = 1.0 / (_SQRT2 * s_w)
    win = 0.5 * (erfc((r - r_mid) * inv_sw) - erfc((r + r_mid) * inv_sw))
    w_s = np.empty_like(r)
    c0 = 1.0 / (2.0 * math.pi * math.sqrt(2.0 * math.pi) * sig)
    if kernel == "laplace":
        x = r / (_SQRT2 * sig)
        sm = x < 1e-4
        if np.any(sm):
            x2 = x[sm] ** 2
            w_s[sm] = c0 * (1.0 - x2 / 3.0 + x2 * x2 / 10.0 - x2**3 / 42.0)
        if np.any(~sm):
            w_s[~sm] = erf(x[~sm]) / (4.0 * math.pi * r[~sm])
    else:
        lam = float(kappa)
        ls, u, lr = lam * sig / _SQRT2, r / (_SQRT2 * sig), lam * r
        e_ul = np.exp(-u * u - ls * ls)
        tp = e_ul * erfcx(u + ls)
        tm = (
            np.exp(-lr) * erfc(ls - u) if np.all(ls - u >= -6.0)
            else np.where(
                ls - u >= 0.0, e_ul * erfcx(ls - u),
                2.0 * np.exp(-lr) - e_ul * erfcx(u - ls),
            )
        )
        sm = r < 1e-6 * sig
        if np.any(sm):
            w_s[sm] = math.exp(-ls * ls) * c0 - (lam / (4.0 * math.pi)) * float(
                erfc(ls)
            )
        if np.any(~sm):
            w_s[~sm] = (tm - tp) / (8.0 * math.pi * r[~sm])
    return _f64(r), _f64(4.0 * math.pi * (r * r) * w_s * win * w)


def _eval_pareto_root_fourier_3d(
    kernel: ParetoKernelKind, kappa: float,
    k_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    sigma_root: float, r_trunc: float,
) -> np.ndarray:
    """Evaluate smoothly truncated 3D Laplace/Yukawa root Fourier symbol."""
    kn = np.sqrt(k_grid[0] ** 2 + k_grid[1] ** 2 + k_grid[2] ** 2)
    uk, inv = np.unique(kn.ravel(), return_inverse=True)
    rn, wt = _cached_root_radial_quad_3d(
        kernel, float(kappa), float(sigma_root), float(r_trunc)
    )
    vals = np.empty(uk.size, dtype=np.float64)
    for i0 in range(0, uk.size, 512):
        i1 = min(uk.size, i0 + 512)
        vals[i0:i1] = np.sinc(np.outer(uk[i0:i1], rn) * _INV_PI) @ wt
    return vals[inv].reshape(kn.shape)


@lru_cache(maxsize=64)
def _select_dmk_proxy_order(
    k_max_times_b: float, sigma_fine_over_b: float, tol: float
) -> int:
    """Select smallest even GL proxy order ``P`` for kernel-weighted PWs."""
    kbm, sfb, tgt = float(k_max_times_b), float(sigma_fine_over_b), 0.3 * float(tol)
    ut, kbs = np.linspace(-1.0, 1.0, 65), np.linspace(0.0, kbm, 25)[1:]
    damp = np.exp(-0.5 * (sfb * kbs) ** 2)
    for pev in range(8, 74, 2):
        xi = leggauss(pev)[0]
        lm = evaluate_lagrange_basis_1d_all(
            xi, ut, weights=barycentric_lagrange_weights(xi)
        ).T
        worst = 0.0
        for kb, df in zip(kbs, damp, strict=True):
            om = 0.5 * float(kb)
            ec = float(np.max(np.abs(lm @ np.cos(om * xi) - np.cos(om * ut))))
            es = float(np.max(np.abs(lm @ np.sin(om * xi) - np.sin(om * ut))))
            worst = max(worst, float(df) * max(ec, es))
            if worst > tgt:
                break
        if worst <= tgt:
            return pev
    return 72


@lru_cache(maxsize=64)
def _build_dmk_1d_transfer_mats(
    q: int, p_proxy: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached 1D GL proxy transfer matrices ``(den2pc, pc2pot, c2p0..p2c1)``."""
    xq, (xip, wp) = 0.5 * leggauss(q)[0], leggauss(p_proxy)
    xp, wp_u = 0.5 * xip, 0.5 * wp
    bwq, bwp = barycentric_lagrange_weights(xq), barycentric_lagrange_weights(xp)
    pc2p = _f64(evaluate_lagrange_basis_1d_all(xp, xq, weights=bwp).T)
    d2pc = _f64(
        wp_u[:, None] * evaluate_lagrange_basis_1d_all(xq, xp, weights=bwq).T
    )
    p2c0, p2c1 = (
        _f64(evaluate_lagrange_basis_1d_all(xp, 0.5 * xp + s, weights=bwp).T)
        for s in (-0.25, 0.25)
    )
    return d2pc, pc2p, _f64(p2c0.T), _f64(p2c1.T), p2c0, p2c1


@lru_cache(maxsize=64)
def _build_dmk_sym_pw_mats(
    p_proxy: int, n_pw: int, h_pw_times_b: float
) -> tuple[np.ndarray, ...]:
    """Cached real parity-folded PW transforms and 1D colleague shift tables."""
    xph, mh = 0.5 * leggauss(p_proxy)[0][: p_proxy // 2], n_pw // 2
    kh = np.arange(mh + 1, dtype=np.float64) * float(h_pw_times_b)
    kf = np.arange(-mh, mh + 1, dtype=np.float64) * float(h_pw_times_b)
    ang = kh[:, None] * xph[None]
    cf, sf = _f64(np.cos(ang)), _f64(np.sin(ang))
    return (
        cf, sf, _f64(cf.T), _f64(sf.T),
        _f64(np.cos(kf)), _f64(np.sin(kf)), _f64(np.cos(kh)), _f64(np.sin(kh)),
    )


def _octant_einsum_3d(
    m0: np.ndarray, m1: np.ndarray, oi: int, arr: np.ndarray
) -> np.ndarray:
    """Contract 3D tensor with per-axis octant matrices ``(m0, m1)``."""
    return np.einsum(
        "ai,bj,ck,ijk->abc", m1 if (oi & 4) else m0, m1 if (oi & 2) else m0,
        m1 if (oi & 1) else m0, arr,
    )


def _apply_axis3_dmk(
    self: Any, m0: np.ndarray, m1: np.ndarray, src: np.ndarray,
    octs: np.ndarray | None, scale: float, ni: int, no: int, tag: str | None,
) -> np.ndarray:
    """Apply separable 3D uniform or octant-selected contractions via Loopty."""
    from volumential.fmm._pareto_kernels import native_c_pareto_kernel

    nb = int(src.shape[0])
    knl = native_c_pareto_kernel("dmk_axis0_contract_rot", "<f8", parallel=(nb >= 4))
    al = self._dmk_tmp if tag is not None else (lambda _s, sh: np.empty(sh))
    t1, t2 = al(f"{tag}_1", (nb, ni * ni, no)), al(f"{tag}_2", (nb, ni * no, no))
    t3, zs = al(f"{tag}_3", (nb, no * no, no)), np.zeros(nb, np.int32)
    ss = (
        (zs, zs, zs) if octs is None
        else tuple(_i32((octs >> sh) & 1) for sh in (2, 1, 0))
    )
    knl(m0, m1, ss[0], float(scale), src.reshape(nb, ni, ni * ni), t1)
    knl(m0, m1, ss[1], 1.0, t1.reshape(nb, ni, ni * no), t2)
    knl(m0, m1, ss[2], 1.0, t2.reshape(nb, ni, no * no), t3)
    return t3.reshape(nb, no**3)


class FastNativeBoxDMK:
    """Compiled Loopty Native-C 3D Box-DMK with cached ``< 50 ms`` setup."""

    def __init__(
        self, tree: VolumeOctree3D, *, quad_order: int,
        kernel: ParetoKernelKind = "laplace", kappa: float = 0.0,
        tol: float = 1.0e-9, backend: ParetoBackend = "auto",
    ) -> None:
        t0 = time.perf_counter()
        self.tree, self.quad_order = tree, int(quad_order)
        self.n_q = self.quad_order**3
        self.kernel, self.kappa, self.tol = kernel, float(kappa), float(tol)
        self.backend: ParetoBackend = backend
        self.n_leaves, self.n_dof = tree.n_leaves, tree.n_leaves * self.n_q
        if self.kernel == "yukawa" and (
            not math.isfinite(self.kappa) or self.kappa <= 0.0
        ):
            raise ValueError(f"Yukawa requires finite kappa > 0, got {kappa!r}")

        self.plan: _ParetoDMKPlanSpec = _pareto_select_dmk_plan(
            tree.root_extent, max(0, tree.max_level), eps=min(0.05, 10.0 * self.tol)
        )
        rl = self.plan.root_level
        d0 = self.plan.diff_levels[0] if self.plan.diff_levels else rl
        self.proxy_order = max(
            _select_dmk_proxy_order(
                sp.k_max * sp.box_extent, sp.sigma_fine / sp.box_extent, self.tol
            )
            for sp in (rl, d0)
        )
        self.n_p = self.proxy_order**3
        (
            self._den2pc, self._pc2pot, self._c2p_0, self._c2p_1,
            self._p2c_0, self._p2c_1,
        ) = _build_dmk_1d_transfer_mats(self.quad_order, self.proxy_order)
        self._leaf2p_0, self._leaf2p_1, self._p2leaf_0, self._p2leaf_1 = (
            _f64(a @ b) for a, b in (
                (self._c2p_0, self._den2pc), (self._c2p_1, self._den2pc),
                (self._pc2pot, self._p2c_0), (self._pc2pot, self._p2c_1),
            )
        )

        def _fused(pm: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...] | None:
            if self.quad_order & 1:
                return None
            cf, sf, ci, si = pm[:4]
            ph, qh = self.proxy_order // 2, self.quad_order // 2
            dh, mh = self._den2pc[ph:, :qh][::-1], self._pc2pot[:qh, ph:][:, ::-1]
            return tuple(_f64(m) for m in (
                cf @ (self._den2pc[:ph, :qh] + dh),
                sf @ (self._den2pc[:ph, :qh] - dh),
                (self._pc2pot[:qh, :ph] + mh) @ ci,
                (self._pc2pot[:qh, :ph] - mh) @ si,
            ))

        def _eval_kft(sp: _ParetoDMKLevelSpec, is_r: bool) -> np.ndarray:
            return self._build_half_kft(
                sp.k_1d, sp.h_pw, is_root=is_r,
                sigma_fine=sp.sigma_fine, sigma_coarse=sp.sigma_coarse,
            )

        self._root_pw_mats = _build_dmk_sym_pw_mats(
            self.proxy_order, rl.n_pw, rl.h_pw * rl.box_extent
        )
        self._root_leaf_pw = _fused(self._root_pw_mats)
        self._root_kft = _eval_kft(rl, True)
        self._diff_pw_mats = [
            _build_dmk_sym_pw_mats(self.proxy_order, s.n_pw, s.h_pw * s.box_extent)
            for s in self.plan.diff_levels
        ]
        self._diff_leaf_pw = [_fused(pm) for pm in self._diff_pw_mats]
        self._diff_kft = [_eval_kft(s, False) for s in self.plan.diff_levels]

        self._level_box_is_leaf: list[np.ndarray] = []
        self._level_box_slot: list[np.ndarray] = []
        self._level_int_ranges: list[tuple[int, int]] = []
        self._parent_level_meta: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for lv in range(tree.n_levels):
            b0, b1 = int(tree.level_starts[lv]), int(tree.level_starts[lv + 1])
            isl = _i32(tree.box_is_leaf[b0:b1])
            self._level_box_is_leaf.append(isl)
            self._level_box_slot.append(_i32(np.where(
                isl == 1, tree.box_to_leaf[b0:b1], tree.box_to_internal[b0:b1]
            )))
            im = isl == 0
            if np.any(im):
                iids = tree.box_to_internal[b0:b1][im]
                self._level_int_ranges.append((int(iids[0]), int(iids[-1]) + 1))
                if lv < tree.max_level:
                    pb = np.arange(b0, b1, dtype=np.int32)[im]
                    ch = tree.box_children[pb]
                    v, cs = ch >= 0, np.where(ch >= 0, ch, 0)
                    ci = _i32(np.where(v, tree.box_is_leaf[cs], -1))
                    csl = _i32(np.where(
                        ci == 1, tree.box_to_leaf[cs],
                        np.where(v, tree.box_to_internal[cs], -1),
                    ))
                    self._parent_level_meta[lv] = (
                        _i32(tree.box_to_internal[pb]), ci, csl
                    )
            else:
                self._level_int_ranges.append((0, 0))

        self._all_topos = tree.all_box_level_topologies()
        self._same_topos = tree.same_level_leaf_topologies()
        sr_f, need_c = self.plan.sigma_root / tree.root_extent, not tree.is_uniform
        self._local_sog_finest: dict[int, FastSOGList1Engine] = {}
        self._local_sog_coarse: dict[int, FastSOGList1Engine] = {}

        def _mk(hb: float, sr: float, *, cross: bool) -> FastSOGList1Engine:
            kb = 0.0 if self.kernel == "laplace" else self.kappa * hb
            return FastSOGList1Engine(
                self.quad_order, kernel=self.kernel, kappa=self.kappa,
                box_extent=hb, tol=self.tol, cross_level=cross,
                custom_expansion=_build_dmk_local_sog_expansion(
                    self.quad_order, sr, kb, self.tol, cross_level_margin=cross
                ),
            )

        if self.kernel == "laplace":
            self._unit_local_finest: FastSOGList1Engine | None = _mk(
                1.0, sr_f, cross=False
            )
            self._local_sog_finest[tree.max_level] = self._unit_local_finest
            self._unit_local_coarse: FastSOGList1Engine | None = (
                _mk(1.0, 0.5 * sr_f, cross=True) if need_c else None
            )
            if self._unit_local_coarse is not None:
                self._local_sog_coarse = {
                    lv: self._unit_local_coarse
                    for lv in self._same_topos if lv < tree.max_level
                }
        else:
            self._unit_local_finest = self._unit_local_coarse = None
            if tree.max_level in self._same_topos:
                hm = tree.root_extent * (0.5**tree.max_level)
                self._local_sog_finest[tree.max_level] = _mk(hm, sr_f, cross=False)
            clvs = {lv for lv in self._same_topos if lv < tree.max_level}
            if need_c:
                for grp in (tree.cross_list1_c2f, tree.cross_list1_f2c):
                    if grp.n_pairs > 0:
                        clvs.update(int(x) for x in np.unique(grp.pair_coarse_level))
            self._local_sog_coarse = {
                lv: _mk(tree.root_extent * (0.5**lv), 0.5 * sr_f, cross=True)
                for lv in sorted(clvs)
            }
        self._dmk_buf_pool: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}
        self.setup_time_s = time.perf_counter() - t0
        self.last_timing: ParetoVolumeTiming | None = None

    def _dmk_tmp(self, slot: str, shape: tuple[int, ...]) -> np.ndarray:
        """Return a reusable scratch buffer for small DMK tensors (<= 1 MiB)."""
        if 8 * math.prod(shape) <= 1_000_000:
            key = (slot, shape)
            arr = self._dmk_buf_pool.get(key)
            if arr is None:
                arr = np.empty(shape, float)
                if len(self._dmk_buf_pool) < 12:
                    self._dmk_buf_pool[key] = arr
            return arr
        return np.empty(shape, float)

    def _build_half_kft(
        self, k_1d: np.ndarray, h_pw: float, *, is_root: bool,
        sigma_fine: float, sigma_coarse: float,
    ) -> np.ndarray:
        """Build real half-spectrum ``(npw, npw, nh)`` kernel FT table."""
        kx, ky, kz = np.meshgrid(
            k_1d, k_1d, k_1d[int(k_1d.size) // 2 :], indexing="ij"
        )
        hat = (
            _eval_pareto_root_fourier_3d(
                self.kernel, self.kappa, (kx, ky, kz), sigma_fine,
                math.sqrt(3.0) * self.tree.root_extent,
            ) if is_root else _eval_pareto_diff_fourier_3d(
                self.kernel, self.kappa, (kx, ky, kz), sigma_fine, sigma_coarse
            )
        )
        kft = np.asarray(hat, float) * ((float(h_pw) / (2.0 * math.pi)) ** 3)
        kft[:, :, 1:] *= 2.0
        return _f64(kft)

    def _run_tree_pass_loopty(
        self, p_ids: np.ndarray, ch_isl: np.ndarray, ch_slot: np.ndarray,
        leaf_vol: float, f_2d: np.ndarray, int_buf: np.ndarray, out: np.ndarray,
        *, upward: bool,
    ) -> None:
        """Execute DMK upward or downward octant proxy pass via Loopty."""
        q, p, np_ = self.quad_order, self.proxy_order, int(p_ids.size)
        if np_ == 0:
            return
        p2d = np.broadcast_to(p_ids[:, None], (np_, 8))
        o2d = np.broadcast_to(np.arange(8, dtype=np.int32)[None], (np_, 8))
        bchk = max(8, 4_000_000 // max(1, max(q, p) ** 3 * 8))
        specs = (
            (
                (1, self._leaf2p_0, self._leaf2p_1, f_2d, leaf_vol, q, p),
                (0, self._c2p_0, self._c2p_1, int_buf, 1.0, p, p),
            ) if upward else (
                (1, self._p2leaf_0, self._p2leaf_1, out, 1.0, p, q),
                (0, self._p2c_0, self._p2c_1, int_buf, 1.0, p, p),
            )
        )
        for is_l, m0, m1, ab, sc, ni, no in specs:
            mask = ch_isl == is_l
            if not np.any(mask):
                continue
            slots, octs, pars = ch_slot[mask], o2d[mask], p2d[mask]
            nc = int(slots.size)
            for c0 in range(0, nc, bchk):
                c1 = min(nc, c0 + bchk)
                srcc = _f64(ab[slots[c0:c1]] if upward else int_buf[pars[c0:c1]])
                res = _apply_axis3_dmk(
                    self, m0, m1, srcc, octs[c0:c1], sc, ni, no,
                    "u" if upward else "d",
                )
                if upward:
                    if nc == np_ * 8 and c0 == 0 and c1 == nc:
                        int_buf[p_ids] += res.reshape(np_, 8, self.n_p).sum(axis=1)
                    else:
                        np.add.at(int_buf, pars[c0:c1], res)
                else:
                    ab[slots[c0:c1]] += res

    def _run_pw_level_numpy(
        self, lev: int, topo: SparseSweepTopology, pw_mats: tuple[np.ndarray, ...],
        kft: np.ndarray, f_2d: np.ndarray, int_pc: np.ndarray, int_pp: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Pure-NumPy exact reference for one DMK plane-wave level."""
        _, _, _, _, sfr, sfi, shr, shi = pw_mats
        npw, nh, p = int(sfr.size), int(shr.size), self.proxy_order
        xp = 0.5 * leggauss(p)[0]
        spec = self.plan.root_level if lev == -1 else self.plan.diff_levels[lev]
        k1b = spec.k_1d * spec.box_extent
        bl = self.tree.root_extent * (1.0 if lev == -1 else 0.5**lev)
        idx = 0 if lev == -1 else lev
        isl, slot = self._level_box_is_leaf[idx], self._level_box_slot[idx]
        ef = np.exp(-1j * np.outer(k1b, xp))
        eh = np.exp(-1j * np.outer(k1b[npw // 2 :], xp))
        efi, ehi = np.conj(ef.T), np.conj(eh.T)
        sh_f, sh_h = sfr + 1j * sfi, shr + 1j * shi
        n0, n1, n2 = topo.n_s0, topo.n_s1, topo.n_s2
        pw0 = np.empty((n0, npw, npw, nh), np.complex128)
        for b in range(n0):
            si = int(slot[b])
            pc = (
                (bl**3) * _octant_einsum_3d(
                    self._den2pc, self._den2pc, 0,
                    f_2d[si].reshape((self.quad_order,) * 3),
                ) if isl[b] == 1 else int_pc[si].reshape(p, p, p)
            )
            pw0[b] = np.einsum("ai,bj,ck,ijk->abc", ef, ef, eh, pc)

        def _sh(
            src: np.ndarray, nbr: np.ndarray, sh: np.ndarray, ax: int, no: int
        ) -> np.ndarray:
            dst = np.zeros((no, npw, npw, nh), np.complex128)
            sh_b = sh[(None,) * ax + (slice(None),) + (None,) * (2 - ax)]
            for col, fac in ((1, 1.0), (0, sh_b), (2, np.conj(sh_b))):
                msk = nbr[:, col] >= 0
                if np.any(msk):
                    dst[msk] += fac * src[nbr[msk, col]]
            return dst

        loc = _sh(_sh(_sh(pw0, topo.x_nbr, sh_f, 0, n1), topo.y_nbr, sh_f, 1, n2),
                  topo.z_nbr, sh_h, 2, n0) * kft[None]
        for b in range(n0):
            pp = np.real(np.einsum("ia,jb,kc,abc->ijk", efi, efi, ehi, loc[b]))
            if isl[b] == 1:
                out[int(slot[b])] += _octant_einsum_3d(
                    self._pc2pot, self._pc2pot, 0, pp
                ).ravel()
            else:
                int_pp[int(slot[b])] += pp.ravel()

    def _run_pw_level_loopty(
        self, topo: SparseSweepTopology, isl: np.ndarray, slot: np.ndarray,
        i0_l: int, leaf_vol: float, pw_mats: tuple[np.ndarray, ...],
        lf_mats: tuple[np.ndarray, ...] | None, kft: np.ndarray, f_2d: np.ndarray,
        pc_lev: np.ndarray, int_buf: np.ndarray, out: np.ndarray,
    ) -> None:
        """Execute one DMK plane-wave level pass via Loopty Native-C kernels."""
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        cf, sf, ci, si, sfr, sfi, shr, shi = pw_mats
        q, p = self.quad_order, self.proxy_order
        npw, nh = int(sfr.size), int(shr.size)
        n0, n1, n2 = topo.n_s0, topo.n_s1, topo.n_s2
        if n0 == 0:
            return

        def _pr(tag: str, sh: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
            return self._dmk_tmp(f"{tag}r", sh), self._dmk_tmp(f"{tag}i", sh)

        def _run_pw(
            kn_z: str, kn_a: str, a_in: tuple[np.ndarray, ...], na: int,
            cz: np.ndarray, sz: np.ndarray, ca: np.ndarray, sa: np.ndarray,
            nhs: int, sc: float, *, fwd: bool,
        ) -> Any:
            nb = int(a_in[0].shape[0])
            kz = native_c_pareto_kernel(kn_z, "<f8", parallel=(nb >= 4))
            ka1 = native_c_pareto_kernel(kn_a, "<f8", parallel=(nb >= 4))
            ka2 = native_c_pareto_kernel(kn_a, "<f8", parallel=(nb * na >= 8))
            if fwd:
                t1r, t1i = _pr("f1", (nb, na * na, nhs))
                kz(cz, sz, float(sc), a_in[0].reshape(nb, na * na, na), t1r, t1i)
                t2r, t2i = _pr("f2", (nb * na, npw, nhs))
                ka2(
                    ca, sa, t1r.reshape(nb * na, na, nhs),
                    t1i.reshape(nb * na, na, nhs), t2r, t2i,
                )
                pr, pi = _pr("fp", (nb, npw, npw * nhs))
                ka1(
                    ca, sa, t2r.reshape(nb, na, npw * nhs),
                    t2i.reshape(nb, na, npw * nhs), pr, pi,
                )
                return pr.reshape(nb, npw, npw, nhs), pi.reshape(nb, npw, npw, nhs)
            cit, sit = _f64(ca.T), _f64(sa.T)
            b1r, b1i = _pr("b1", (nb, na, npw * nhs))
            ka1(
                cit, sit, b1r, b1i,
                a_in[0].reshape(nb, npw, npw * nhs),
                a_in[1].reshape(nb, npw, npw * nhs),
            )
            b2r, b2i = _pr("b2", (nb * na, na, nhs))
            ka2(
                cit, sit, b2r, b2i,
                b1r.reshape(nb * na, npw, nhs), b1i.reshape(nb * na, npw, nhs),
            )
            o3 = np.empty((nb, na * na, na))
            kz(
                _f64(cz.T), _f64(sz.T), 1.0, o3,
                b2r.reshape(nb, na * na, nhs), b2i.reshape(nb, na * na, nhs),
            )
            return o3.reshape(nb, na**3)

        l_idx, i_idx = np.flatnonzero(isl == 1), np.flatnonzero(isl == 0)
        src_i = _f64(pc_lev[slot[i_idx] - i0_l]) if i_idx.size else None
        src_l: np.ndarray | None = None
        if l_idx.size:
            rlf = _f64(f_2d[slot[l_idx]])
            src_l = rlf if lf_mats is not None else _apply_axis3_dmk(
                self, self._den2pc, self._den2pc, rlf, None, leaf_vol, q, p, None
            )
        xt, yt, zt = _get_split_topo(topo)
        ksx = native_c_pareto_kernel("dmk_pw_shift_x", "<f8", parallel=(n1 >= 4))
        ksy = native_c_pareto_kernel("dmk_pw_shift_y", "<f8", parallel=(n2 >= 4))
        ksz = native_c_pareto_kernel("dmk_pw_shift_z_mul", "<f8", parallel=(n0 >= 4))
        mnb = max(n0, n1, n2, 1)
        hchk = max(1, min(nh, 4_000_000 // max(32 * mnb * npw * npw, 1)))
        ichk = max(4, 2_000_000 // max(1, p**3 * 8))
        lchk = max(8, 1_000_000 // max(1, 16 * npw * npw))

        for kz0 in range(0, nh, hchk):
            kz1 = min(nh, kz0 + hchk)
            nhs = kz1 - kz0
            czf, szf, czi, szi = (
                _f64(cf[kz0:kz1]), _f64(sf[kz0:kz1]),
                _f64(ci[:, kz0:kz1]), _f64(si[:, kz0:kz1]),
            )
            lczf, lszf, lczi, lszi = (
                (_f64(lf_mats[0][kz0:kz1]), _f64(lf_mats[1][kz0:kz1]),
                 _f64(lf_mats[2][:, kz0:kz1]), _f64(lf_mats[3][:, kz0:kz1]))
                if lf_mats is not None else (czf, szf, czi, szi)
            )
            p0r, p0i = np.empty((n0, npw, npw, nhs)), np.empty((n0, npw, npw, nhs))
            for ia, buf, na, cz_, sz_, cf_, sf_, sc_, chk in (
                (i_idx, src_i, p, czf, szf, cf, sf, 1.0, ichk),
                (
                    l_idx, src_l, q if lf_mats else p, lczf, lszf,
                    lf_mats[0] if lf_mats else cf, lf_mats[1] if lf_mats else sf,
                    leaf_vol if lf_mats else 1.0, lchk if lf_mats else ichk,
                ),
            ):
                if buf is not None and ia.size:
                    for c0 in range(0, int(ia.size), chk):
                        c1 = min(int(ia.size), c0 + chk)
                        p0r[ia[c0:c1]], p0i[ia[c0:c1]] = _run_pw(
                            "dmk_p2pw_z", "dmk_p2pw_axis", (buf[c0:c1],), na,
                            cz_, sz_, cf_, sf_, nhs, sc_, fwd=True,
                        )
            shrs, shis = _f64(shr[kz0:kz1]), _f64(shi[kz0:kz1])
            kxc = max(1, min(npw, 4_000_000 // max(1, 32 * mnb * npw * nhs)))
            for kx0 in range(0, npw, kxc):
                kx1 = min(npw, kx0 + kxc)
                nkx = kx1 - kx0
                p1r, p1i = (np.empty((n1, nkx, npw * nhs)) for _ in range(2))
                p2r, p2i = (np.empty((n2, nkx, npw, nhs)) for _ in range(2))
                lr, li = (np.empty((n0, nkx * npw, nhs)) for _ in range(2))
                ksx(
                    _f64(p0r[:, kx0:kx1]).reshape(n0, 1, nkx, npw * nhs),
                    _f64(p0i[:, kx0:kx1]).reshape(n0, 1, nkx, npw * nhs),
                    *xt, _f64(sfr[kx0:kx1]), _f64(sfi[kx0:kx1]),
                    p1r.reshape(n1, 1, nkx, npw * nhs),
                    p1i.reshape(n1, 1, nkx, npw * nhs),
                )
                ksy(
                    p1r.reshape(n1, nkx, npw, nhs), p1i.reshape(n1, nkx, npw, nhs),
                    *yt, sfr, sfi, p2r, p2i,
                )
                ksz(
                    p2r.reshape(n2, nkx * npw, 1, nhs),
                    p2i.reshape(n2, nkx * npw, 1, nhs), *zt, shrs, shis,
                    lr.reshape(n0, nkx * npw, 1, nhs),
                    li.reshape(n0, nkx * npw, 1, nhs),
                    _f64(kft[kx0:kx1, :, kz0:kz1]).reshape(nkx * npw, nhs),
                )
                p0r[:, kx0:kx1] = lr.reshape(n0, nkx, npw, nhs)
                p0i[:, kx0:kx1] = li.reshape(n0, nkx, npw, nhs)
                del p1r, p1i, p2r, p2i, lr, li
            loc_r = p0r.reshape(n0, npw * npw, nhs)
            loc_i = p0i.reshape(n0, npw * npw, nhs)
            for ia, dst_a, is_lf, chk in (
                (i_idx, int_buf, False, ichk), (l_idx, out, True, lchk)
            ):
                for c0 in range(0, int(ia.size), chk):
                    sub = ia[c0 : min(int(ia.size), c0 + chk)]
                    lrs, lis = _f64(loc_r[sub]), _f64(loc_i[sub])
                    if is_lf and lf_mats is not None:
                        val = _run_pw(
                            "dmk_pw2p_z", "dmk_pw2p_axis", (lrs, lis), q,
                            lczi, lszi, lf_mats[2], lf_mats[3], nhs, 1.0, fwd=False,
                        )
                    else:
                        pp = _run_pw(
                            "dmk_pw2p_z", "dmk_pw2p_axis", (lrs, lis), p,
                            czi, szi, ci, si, nhs, 1.0, fwd=False,
                        )
                        val = (
                            _apply_axis3_dmk(
                                self, self._pc2pot, self._pc2pot, pp, None, 1.0,
                                p, q, None,
                            ) if is_lf else pp
                        )
                    dst_a[slot[sub]] += val
            del p0r, p0i, loc_r, loc_i
        self._dmk_buf_pool.clear()

    def solve(self, f_leaves: np.ndarray) -> np.ndarray:
        """Evaluate the 3D volume potential on leaf densities *f_leaves*."""
        f_2d, _, osh = _reshape_leaf_input(
            f_leaves, self.n_leaves, self.n_q, np.float64
        )
        tt0, tr = time.perf_counter(), self.tree
        out = np.zeros((self.n_leaves, self.n_q), float)
        use_c = self.backend in ("auto", "c") and pareto_native_c_available()
        if self.backend == "c" and not use_c:
            raise RuntimeError("Compiled Loopty Pareto backend unavailable")
        flops, p, q = 0, self.proxy_order, self.quad_order

        tf0 = time.perf_counter()
        ibuf = np.zeros((max(tr.n_internal, 1), self.n_p), float)

        def _tree_pass(upward: bool) -> int:
            fl = 0
            lvs = range(tr.max_level - 1, -1, -1) if upward else range(tr.max_level)
            for pl in lvs:
                meta = self._parent_level_meta.get(pl)
                if meta is None:
                    continue
                pids, cisl, csl = meta
                lvol = (tr.root_extent * (0.5 ** (pl + 1))) ** 3 if upward else 1.0
                if use_c:
                    self._run_tree_pass_loopty(
                        pids, cisl, csl, lvol, f_2d, ibuf, out, upward=upward
                    )
                else:
                    for ip in range(int(pids.size)):
                        pv = ibuf[int(pids[ip])].reshape(p, p, p)
                        for oi in range(8):
                            kd = int(cisl[ip, oi])
                            if kd < 0:
                                continue
                            s = int(csl[ip, oi])
                            if upward:
                                spc = (
                                    lvol * _octant_einsum_3d(
                                        self._den2pc, self._den2pc, 0,
                                        f_2d[s].reshape(q, q, q),
                                    ) if kd == 1 else ibuf[s].reshape(p, p, p)
                                )
                                pv += _octant_einsum_3d(
                                    self._c2p_0, self._c2p_1, oi, spc
                                )
                            else:
                                cpp = _octant_einsum_3d(
                                    self._p2c_0, self._p2c_1, oi, pv
                                )
                                if kd == 1:
                                    out[s] += _octant_einsum_3d(
                                        self._pc2pot, self._pc2pot, 0, cpp
                                    ).ravel()
                                else:
                                    ibuf[s] += cpp.ravel()
                fl += (
                    int(np.sum(cisl == 1)) * 2 * (q**3 * p + q**2 * p**2 + q * p**3)
                    + int(np.sum(cisl == 0)) * 6 * (p**4)
                )
            return fl

        def _pw_stage(
            ltag: int, idx: int, pwm: tuple[np.ndarray, ...],
            lfm: tuple[np.ndarray, ...] | None, kft: np.ndarray, pc_src: np.ndarray,
        ) -> None:
            i0, i1 = self._level_int_ranges[idx]
            topo, lvol = self._all_topos[idx], (tr.root_extent * (0.5**idx)) ** 3
            if use_c:
                self._run_pw_level_loopty(
                    topo, self._level_box_is_leaf[idx], self._level_box_slot[idx],
                    i0, lvol, pwm, lfm, kft, f_2d, pc_src, ibuf, out,
                )
            else:
                pcf = pc_src
                if ltag >= 0:
                    pcf = np.zeros_like(ibuf)
                    if i1 > i0:
                        pcf[i0:i1] = pc_src
                self._run_pw_level_numpy(
                    ltag, topo, pwm, kft, f_2d, pcf, ibuf, out
                )

        def _pop_pc(idx: int) -> np.ndarray:
            i0, i1 = self._level_int_ranges[idx]
            if i1 <= i0:
                return np.zeros((1, self.n_p), float)
            pc = _f64(ibuf[i0:i1].copy())
            ibuf[i0:i1] = 0.0
            return pc

        flops += _tree_pass(upward=True)
        pc0 = _pop_pc(0)
        _pw_stage(-1, 0, self._root_pw_mats, self._root_leaf_pw, self._root_kft, pc0)
        nr = self.plan.root_level.n_pw
        flops += 2 * (p**3 * nr + p**2 * nr**2 + p * nr**3)

        for lv, ds in enumerate(self.plan.diff_levels):
            _pw_stage(
                lv, lv, self._diff_pw_mats[lv], self._diff_leaf_pw[lv],
                self._diff_kft[lv], pc0 if lv == 0 else _pop_pc(lv),
            )
            self._dmk_buf_pool.clear()
            nd, nlf = ds.n_pw, int(np.sum(self._level_box_is_leaf[lv] == 1))
            ns0 = self._all_topos[lv].n_s0
            flops += (
                (ns0 - nlf) * 2 * (p**3 * nd + p**2 * nd**2 + p * nd**3)
                + nlf * 2 * (q**3 * nd + q**2 * nd**2 + q * nd**3)
                + ns0 * 18 * (nd * nd * ((nd + 1) // 2))
            )

        flops += _tree_pass(upward=False)
        t_far = time.perf_counter() - tf0
        ibuf = pc0 = np.empty((0, 0), float)
        self._dmk_buf_pool.clear()

        tn0 = time.perf_counter()
        flops += _apply_tree_same_level_sog(
            self._same_topos,
            lambda lv: (
                self._local_sog_finest[lv]
                if lv == tr.max_level else self._local_sog_coarse[lv]
            ),
            lambda lv: (
                (tr.root_extent * (0.5**lv)) ** 2
                if self.kernel == "laplace" else 1.0
            ),
            f_2d, out, self.n_leaves, self.backend,
        )
        t_near = time.perf_counter() - tn0

        tc0 = time.perf_counter()
        if not tr.is_uniform:
            c_grps: tuple[tuple[Literal["c2f", "f2c"], CrossLevelPairGroup], ...] = (
                ("c2f", tr.cross_list1_c2f), ("f2c", tr.cross_list1_f2c),
            )
            for dn, grp in c_grps:
                flops += _apply_tree_cross_group_sog(
                    dn, grp, tr.root_extent,
                    self._unit_local_coarse if self.kernel == "laplace" else None,
                    self._local_sog_coarse, f_2d, out, self.backend,
                )
        t_cross = time.perf_counter() - tc0
        ttot = time.perf_counter() - tt0
        self.last_timing = ParetoVolumeTiming(
            self.setup_time_s, t_near, t_far, t_cross, ttot, flops,
            (flops / max(ttot, 1e-12)) * 1e-9, _read_vmhwm_mb(),
            tr.n_boxes, self.n_leaves, self.n_dof,
        )
        return out.reshape(osh)
