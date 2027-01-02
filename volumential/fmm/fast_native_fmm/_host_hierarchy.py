# SPDX-License-Identifier: MIT
"""Pure-host 6-cone exponential M2L hierarchy planner and execution engine."""

from __future__ import annotations

import itertools
import time
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import numpy as np

from volumential._runtime import precision as _prec
from volumential._runtime.native_c_backend import SolverCalls
from volumential.fmm import _exp_m2l_native_c as _m2l_c
from volumential.fmm.fast_native_fmm._types import FastKernelKind, _c, _csr_offsets
from volumential.tree.geometry import (
    encode_lexicographic_grid_keys as _pack_keys_3d,
)


_MS_BASE = (
    "src_children", "src_valid", "merge_re", "merge_im", "slab_starts",
    "slab_sbox", "slab_cid", "slab_phi_re", "slab_phi_im",
)
_HostLevelM2LOps = SimpleNamespace


class _HostDirectCone(SimpleNamespace):
    pass


class _HostLevelM2LPlan(SimpleNamespace):
    pass


class _HostHierarchyPlan(SimpleNamespace):
    pass


def _dense_lut(size: int, keys: np.ndarray) -> np.ndarray:
    lut = np.full(size, -1, dtype=np.int32)
    lut[keys] = np.arange(keys.size, dtype=np.int32)
    return lut


def _unpack_keys_3d(keys: np.ndarray, nb: int) -> tuple[np.ndarray, ...]:
    z, rem = keys % nb, keys // nb
    return rem // nb, rem % nb, z


def _wrap_ms(h: dict[str, Any] | None, extra: tuple[str, ...]) -> Any:
    return None if h is None else SimpleNamespace(
        n_src_slabs=h["n_src_slabs"], n_tgt_slabs=h["n_tgt_slabs"],
        **{f"{k}_dev": h[k] for k in (*_MS_BASE, *extra)},
    )


@lru_cache(maxsize=64)
def _build_host_level_m2l_ops_cached(
    order: int, gamma_key: float, tol: float, work_dtype_str: str
) -> _HostLevelM2LOps:
    from volumential.fmm import exp_m2l as _em

    dt, i32, p = np.dtype(work_dtype_str), np.int32, int(order)
    rule = _em.build_exp_m2l_quadrature(float(tol), kappa_b=float(gamma_key))
    oh = _em.build_m2e_e2l_operators(p, rule)
    pw = [_em._pack_wigner_block_diag(p, w)
          for w in _em.build_wigner_axis_rotations(p)]
    wn = ("w_z2y_dev", "w_z2x_dev", "w_y2z_dev", "w_x2z_dev")
    i32_k = ("ch_re_idx", "ch_im_idx", "ch_is_imag", "sh_to_ch")
    return _HostLevelM2LOps(
        order=oh.order, n_sh=oh.n_sh, n_ch=oh.n_ch, n_lam=oh.n_lam, box_extent=1.0,
        kappa_b=float(gamma_key), rule=rule, w_col_dev=_c(pw[0][1], i32),
        **dict(zip(wn, (_c(x[0], dt) for x in pw), strict=True)),
        **{f"{k}_dev": _c(getattr(oh, k), i32) for k in i32_k},
        rad_even_val_dev=_c(np.transpose(oh.rad_even_val, (1, 2, 0)), dt),
        rad_even_col_dev=_c(oh.rad_even_col.T, i32),
        rad_odd_val_dev=_c(np.transpose(oh.rad_odd_val, (1, 2, 0)), dt),
        rad_odd_col_dev=_c(oh.rad_odd_col.T, i32),
        rad_e2l_val_dev=_c(oh.rad_e2l_val.T, dt), sh_z_par_dev=_c(oh.sh_z_par, dt),
        ring_of_mode_dev=tuple(_c(a, i32) for a in rule.ring_of_mode_by_axis),
        ring_starts_dev=tuple(_c(a, i32) for a in rule.ring_starts_by_axis),
        ring_mode_idx_dev=tuple(np.arange(m, dtype=i32)
                                for m in rule.mode_counts_by_axis),
        az_m2e_re_dev=tuple(_c(a.T, dt) for a in oh.az_m2e_re_by_axis),
        az_m2e_im_dev=tuple(_c(a.T, dt) for a in oh.az_m2e_im_by_axis),
        az_e2l_dev=tuple(_c(a, dt) for a in oh.az_e2l_by_axis),
        shift_re_dev=tuple(_c(a, dt) for a in rule.shift_re_by_cone[:6]),
        shift_im_dev=tuple(_c(a, dt) for a in rule.shift_im_by_cone[:6]),
    )


def _get_host_level_m2l_ops(
    order: int, box_extent: float, kappa: float, tol: float,
    work_dtype: np.dtype[Any],
) -> _HostLevelM2LOps:
    gamma = float(kappa) * float(box_extent)
    gkey = 0.0 if gamma == 0.0 else float(f"{gamma:.12g}")
    base = _build_host_level_m2l_ops_cached(
        int(order), gkey, float(tol), np.dtype(work_dtype).str
    )
    return _HostLevelM2LOps(**(vars(base) | {
        "box_extent": float(box_extent), "kappa_b": gamma,
    }))


@lru_cache(maxsize=1)
def _list2_offsets_by_cone() -> tuple[tuple[tuple[int, int, int, int], ...], ...]:
    from volumential.fmm.exp_m2l import canonical_list2_cone_tables

    _, cone_lut, cid_lut = canonical_list2_cone_tables()
    out: list[list[tuple[int, int, int, int]]] = [[] for _ in range(6)]
    for dx, dy, dz in itertools.product(range(-3, 4), repeat=3):
        if max(abs(dx), abs(dy), abs(dz)) >= 2:
            pk = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
            out[int(cone_lut[pk])].append((dx, dy, dz, int(cid_lut[pk])))
    return tuple(tuple(lst) for lst in out)


def _build_host_level_m2l_plan(
    level: int, coords: np.ndarray, nb: int, ops: _HostLevelM2LOps,
    work_dtype: np.dtype[Any], *, use_merge_shift: bool = True,
) -> _HostLevelM2LPlan:
    from volumential.fmm.taylor_m2l.plans import _m2l_plan as _mp

    n_lev, i32 = int(coords.shape[0]), np.int32
    cell_to_box = _dense_lut(nb**3, _pack_keys_3d(coords, nb))
    mz_p, mz_n, my_p, my_n = (
        [_wrap_ms(fn(s, coords, coords, ops.rule, work_dtype), ks)
         for fn, ks in (
             (_mp._build_merge_shift_z_host, _mp._Z_KEYS),
             (_mp._build_merge_shift_y_host, _mp._Y_KEYS),
         ) for s in (+1, -1)]
        if (use_merge_shift and n_lev >= 16 and nb >= 4) else (None,) * 4
    )

    def _stub(n_p: int) -> _HostDirectCone:
        return _HostDirectCone(
            starts_dev=np.zeros(n_lev + 1, i32), sbox_dev=np.empty(0, i32),
            cid_dev=np.empty(0, i32), n_pairs=n_p,
        )

    offsets, t_par = _list2_offsets_by_cone(), coords >> 1
    t_all, direct_cones, n_total = np.arange(n_lev, dtype=i32), [], 0
    for cone_id, mh in enumerate((mz_p, mz_n, my_p, my_n, None, None)):
        if mh is not None:
            n_est = int(mh.slab_sbox_dev.size)
            n_total += n_est
            direct_cones.append(_stub(n_est))
            continue
        tl, sl, cl = [], [], []
        for dx, dy, dz, cid in offsets[cone_id]:
            sc = coords - np.asarray((dx, dy, dz), np.int64)
            ic = np.flatnonzero(
                np.all((sc >= 0) & (sc < nb), axis=1)
                & np.all(np.abs(t_par - (sc >> 1)) <= 1, axis=1)
            )
            if ic.size and np.any(hit := (ssl := cell_to_box[
                _pack_keys_3d(sc[ic], nb)
            ]) >= 0):
                tl.append(t_all[ic][hit])
                sl.append(ssl[hit])
                cl.append(np.full(int(np.sum(hit)), cid, i32))
        if not tl:
            direct_cones.append(_stub(0))
        else:
            ct, cs, cc = np.concatenate(tl), np.concatenate(sl), np.concatenate(cl)
            ord_ = np.argsort(ct, kind="stable")
            n_total += int(cs.size)
            direct_cones.append(_HostDirectCone(
                starts_dev=_csr_offsets(np.bincount(ct[ord_], minlength=n_lev)),
                sbox_dev=_c(cs[ord_], i32), cid_dev=_c(cc[ord_], i32),
                n_pairs=int(cs.size),
            ))
    return _HostLevelM2LPlan(
        level=int(level), n_src_lev=n_lev, n_tgt_lev=n_lev, ops=ops,
        direct_cones=tuple(direct_cones), merge_z_pos=mz_p, merge_z_neg=mz_n,
        merge_y_pos=my_p, merge_y_neg=my_n, n_total_pairs=n_total,
    )


def _build_host_hierarchy_plan(
    parent_level: int, parent_coords: np.ndarray, child_coords: np.ndarray, *,
    order: int, root_extent: float, kappa: float, work_dtype: np.dtype[Any],
    use_rsr: bool,
) -> _HostHierarchyPlan | None:
    from volumential.fmm import exp_m2l as _em

    child_level, n_ch = parent_level + 1, int(child_coords.shape[0])
    if n_ch == 0 or parent_coords.shape[0] == 0:
        return None
    dt, i32, nb_p = np.dtype(work_dtype), np.int32, 1 << parent_level
    child_parents = _dense_lut(nb_p**3, _pack_keys_3d(parent_coords, nb_p))[
        _pack_keys_3d(child_coords >> 1, nb_p)
    ]
    child_octs = (
        (1 - (child_coords[:, 0] & 1)) | ((1 - (child_coords[:, 1] & 1)) << 1)
        | ((1 - (child_coords[:, 2] & 1)) << 2)
    ).astype(i32)
    uniq_p, inv_p = np.unique(child_parents, return_inverse=True)
    if uniq_p.size == 0:
        return None
    c_ids = np.zeros((int(uniq_p.size), 8), i32)
    c_val = np.zeros((int(uniq_p.size), 8), dt)
    c_ids[inv_p, child_octs] = np.arange(n_ch, dtype=i32)
    c_val[inv_p, child_octs] = dt.type(1.0)
    p, kb_c = int(order), float(kappa) * float(root_extent) * (0.5**child_level)
    n_sh = (p + 1) ** 2
    if use_rsr:
        rsr_ops: Any = _em.build_exp_rsr_m2m_operators(p, kappa_b_child=kb_c)
        t_m2m_h = np.zeros((1, 1), dt)
        t_l2l_v, t_l2l_r = np.zeros((1, 1, 1), dt), np.zeros((1, 1, 1), i32)
    else:
        rsr_ops = None
        t_raw = _em.build_octant_m2m_matrix(p, kappa_b_child=kb_c)
        t_m2m_h, sh_pars = _c(t_raw.T, dt), _em._sh_mode_parities(p)
        groups = [np.flatnonzero(sh_pars == kp).astype(i32) for kp in range(8)]
        k_max = max(int(g.size) for g in groups)
        t_l2l_v = np.zeros((8, k_max, n_sh), dt)
        t_l2l_r = np.zeros((8, k_max, n_sh), i32)
        for p_mu, cols in enumerate(groups):
            for k in range(8):
                if (rows := groups[k ^ p_mu]).size and cols.size:
                    t_l2l_v[k][: rows.size, cols] = t_raw[np.ix_(rows, cols)]
                    t_l2l_r[k][: rows.size, cols] = rows[:, None]
    return _HostHierarchyPlan(
        parent_level=parent_level, child_level=child_level,
        n_parents=int(uniq_p.size), n_active_children=n_ch, child_ids_dev=c_ids,
        child_valid_dev=c_val, parent_local_ids_dev=_c(uniq_p, i32),
        active_child_parent_dev=_c(inv_p, i32),
        active_child_oct_dev=_c(child_octs, i32),
        active_child_dst_dev=np.arange(n_ch, dtype=i32), t_m2m_dev=t_m2m_h,
        t_l2l_val_dev=_c(t_l2l_v, dt), t_l2l_row_dev=_c(t_l2l_r, i32),
        use_rsr_m2m=use_rsr, rsr_ops=rsr_ops,
    )


class _PureHostExpM2LHierarchy:
    def __init__(
        self, leaf_coords: np.ndarray, *, level: int, root_extent: float,
        kernel: FastKernelKind, kappa: float, tol: float, order: int | None = None,
        precision: str = "auto",
        precision_policy: _prec.PrecisionPolicy | None = None,
        use_merge_shift: bool = True, m2m_mode: str = "auto",
        calls: SolverCalls | None = None,
    ) -> None:
        from volumential.fmm import exp_m2l as _em

        self.level, self.nlevels = int(level), int(level) + 1
        self.root_extent, self.kernel = float(root_extent), kernel
        self.kappa, self.tol = float(kappa), float(tol)
        has_fp16 = (
            _prec.device_has_native_fp16(None, backend="loopty-c")
            if precision == "auto" else _prec.device_supports_fp16(None)
        )
        self.precision_report = _prec.resolve_precision(
            precision, eps=self.tol, has_fp16=has_fp16, dtype=np.dtype(np.float64),
            is_complex=False,
            policy=precision_policy or _prec.DEFAULT_PRECISION_POLICY,
        )
        self.use_fp16_e2e = self.precision_report.resolved == "fp16"
        self.work_dtype = np.dtype(
            np.float64 if self.precision_report.resolved == "fp64" else np.float32
        )
        max_kb = self.kappa * self.root_extent * (0.5 ** min(2, max(0, self.level)))
        self.order = (
            _em.select_exp_m2l_order(self.tol, kappa_b=max_kb)
            if order is None else int(order)
        )
        self.n_sh = (self.order + 1) ** 2
        self.m2m_mode = _em.resolve_exp_m2m_mode(
            m2m_mode, self.order, backend="loopty-c", device=None,
            dtype=self.work_dtype, kappa=self.kappa,
        )
        self.use_rsr = self.m2m_mode == "rotate_shift_rotate"
        self._wh_signs = _c(_em._walsh_hadamard_8(), self.work_dtype)
        sh_pars = None if self.use_rsr else _em._sh_mode_parities(self.order)
        self._par_xor = (
            np.zeros((1, 1), np.int32) if sh_pars is None
            else _c(np.bitwise_xor(sh_pars[:, None], sh_pars[None]), np.int32)
        )
        self._solver_calls = SolverCalls() if calls is None else calls
        self._scratch = self._solver_calls.scratch
        cur = _c(leaf_coords, np.int64)
        self.coords_by_level: dict[int, np.ndarray] = {self.level: cur}
        for lev in range(self.level - 1, 1, -1):
            nb_l = 1 << lev
            cur = _c(np.column_stack(_unpack_keys_3d(
                np.unique(_pack_keys_3d(cur >> 1, nb_l)), nb_l
            )), np.int64)
            self.coords_by_level[lev] = cur
        self.m2l_plans = {
            lev: _build_host_level_m2l_plan(
                lev, self.coords_by_level[lev], 1 << lev,
                _get_host_level_m2l_ops(
                    self.order, self.root_extent * (0.5**lev),
                    self.kappa, self.tol, self.work_dtype,
                ), self.work_dtype, use_merge_shift=use_merge_shift,
            ) for lev in range(2, self.nlevels)
        }
        self.hier_plans = {
            p: hp for p in range(2, self.level)
            if (hp := _build_host_hierarchy_plan(
                p, self.coords_by_level[p], self.coords_by_level[p + 1],
                order=self.order, root_extent=self.root_extent, kappa=self.kappa,
                work_dtype=self.work_dtype, use_rsr=self.use_rsr,
            )) is not None
        }

    def _run_hier_pass(
        self, tag: str, levels: range, bufs: dict[int, np.ndarray],
        fn_rsr: Any, fn_std: Any, std_extra: tuple[Any, ...], upward: bool,
    ) -> float:
        t0 = time.perf_counter()
        for plev in levels:
            if (hp := self.hier_plans.get(plev)) is None:
                continue
            fn, extra = (fn_rsr, ()) if hp.use_rsr_m2m else (fn_std, std_extra)
            src, dst = (bufs[plev + 1], bufs[plev]) if upward else (
                bufs[plev], bufs[plev + 1]
            )
            self._solver_calls.run(
                (tag, plev), fn, None, hp, *extra, src, dst, self._scratch
            )
        return time.perf_counter() - t0

    def run_m2m_m2l_l2l(
        self, leaf_mpoles: np.ndarray
    ) -> tuple[np.ndarray, float, float, float]:
        """Run upward M2M, 6-cone M2L, and downward L2L, returning leaf locals."""
        dt, calls = self.work_dtype, self._solver_calls
        if self.level < 2:
            return np.zeros_like(leaf_mpoles, dtype=dt), 0.0, 0.0, 0.0
        if calls.enabled and not calls.active:
            with calls.solving():
                leaf_loc, t_m2m, t_m2l, t_l2l = self.run_m2m_m2l_l2l(leaf_mpoles)
                return calls.release(leaf_loc), t_m2m, t_m2l, t_l2l
        shapes = {
            lev: (int(self.coords_by_level[lev].shape[0]), self.n_sh)
            for lev in range(2, self.nlevels)
        }
        mpoles = {
            lev: calls.zeros(f"mpole {lev}", s, dt)
            for lev, s in shapes.items() if lev < self.level
        } | {self.level: calls.hold(f"mpole {self.level}", leaf_mpoles, dt)}
        locs = {lev: calls.zeros(f"local {lev}", s, dt) for lev, s in shapes.items()}
        t_m2m = self._run_hier_pass(
            "m2m", range(self.level - 1, 1, -1), mpoles,
            _m2l_c.run_exp_rsr_m2m_native_c, _m2l_c.run_exp_m2m_native_c,
            (self._wh_signs, self._par_xor), upward=True,
        )
        t0 = time.perf_counter()
        for lev in range(2, self.nlevels):
            calls.run(
                ("m2l", lev), _m2l_c.run_exp_level_m2l_native_c, None,
                self.m2l_plans[lev], mpoles[lev], locs[lev],
                use_fp16_e2e=self.use_fp16_e2e, scratch_pool=self._scratch,
            )
        t_m2l = time.perf_counter() - t0
        t_l2l = self._run_hier_pass(
            "l2l", range(2, self.level), locs, _m2l_c.run_exp_rsr_l2l_native_c,
            _m2l_c.run_exp_l2l_native_c, (self._wh_signs,), upward=False,
        )
        return locs[self.level], t_m2m, t_m2l, t_l2l
