# SPDX-License-Identifier: MIT
"""Factored O(q^4) 3D List 1 table representation, application, and builders."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _symmetry as _sym, _types as _tp
from ._serialization import _pack_projected_payload, _unpack_projected_payload
from volumential._runtime.host import single_thread_blas
from volumential.fmm._array_memory import retained_bytes
from volumential.fmm.list1_fold import List1Fold, folds_uniform_grid, parity_sign
from volumential.tables import orbits as _orb


_CROSS_SIZE_ORBIT_SIZES = {
    (-3, -1, -1): 24, (-3, -3, -1): 24, (-3, -3, -3): 8,
    (-6, -2, -2): 24, (-6, -6, -2): 24, (-6, -6, -6): 8,
}

if TYPE_CHECKING:
    from volumential.fmm.pde_conforming.basis import BDEquivariantTargetBasis


def _make_orbit_factor(
    oid: int, name: str, offset: tuple[int, int, int], mat: np.ndarray,
    *, tol: float | None, rank_ratio: float, force_svd: bool,
) -> _tp._CanonicalOrbitFactor:
    """Wrap *mat* into a dense or SVD-compressed :class:`_CanonicalOrbitFactor`."""
    sv, rk, cd, ul, vr = _sym._compress_orbit_svd(
        mat, tol=tol, rank_ratio=rank_ratio, force_svd=force_svd
    )
    return _tp._CanonicalOrbitFactor(oid, name, offset, sv, rk, cd, ul, vr)


class List1FactoredTable:
    """Factored :math:`O(q^4)` 3D List 1 boxcode interaction table."""

    config: Any
    quad_order: int
    n_q: int
    n_src_active: int
    n_muted_removed: int
    n_tgt_modes: int
    dtype: np.dtype[Any]
    v_cheb_1d: np.ndarray
    c_gl_to_cheb_1d: np.ndarray
    act_col_indices: np.ndarray
    src_par: np.ndarray
    tgt_par: np.ndarray
    src_perm_gather: np.ndarray
    orbit_factors: tuple[Any, ...]
    cross_size_factors: dict[tuple[int, int, int], Any]
    _cross_size_meta: dict[tuple[int, int, int], tuple[Any, ...]]
    _self_residual_core: Any
    _self_weyl: Any
    _p_act_mut_blocks: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]
    _u_oct_by_par: tuple[np.ndarray, ...] | None
    _s_raw_oct_by_par: tuple[np.ndarray, ...] | None
    _oct_node_idx: np.ndarray | None
    _oct_par_signs: np.ndarray | None
    _grid_folds: dict[tuple[int, int, int, bool], Any]
    _a_perm_blocks: tuple[
        tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] | None, ...
    ]

    def _init_derived_tables(
        self, *, a_perm_blocks: Any | None,
        bd_target: BDEquivariantTargetBasis | None = None,
    ) -> None:
        """Populate parity index, reflection sign, and :math:`B_3` offset maps."""
        from volumential.fmm.pde_conforming.basis import (
            _mode_parity,
            select_chebyshev_mode_indices,
        )

        modes = select_chebyshev_mode_indices(3, self.quad_order, "max")
        cpar = np.asarray([_mode_parity(m) for m in modes], dtype=np.int32)
        self._cheb_par_indices = tuple(
            np.flatnonzero(cpar == p).astype(np.int32) for p in range(8)
        )
        am = np.zeros(self.n_q, dtype=bool)
        am[self.act_col_indices] = True
        self._mut_col_indices = np.flatnonzero(~am).astype(np.int32)
        masks = np.arange(8, dtype=np.int32)[:, None]
        self._src_refl_signs = np.ascontiguousarray(
            parity_sign(masks, self.src_par[None, :]), np.float64
        )
        if self.tgt_par.size > 0:
            self._tgt_refl_signs = np.ascontiguousarray(
                parity_sign(masks, self.tgt_par[None, :]), np.float64
            )
            self._tgt_par_indices: tuple[np.ndarray, ...] = tuple(
                np.flatnonzero(self.tgt_par == p).astype(np.int32) for p in range(8)
            )
            if a_perm_blocks is not None:
                self._a_perm_blocks = a_perm_blocks
            else:
                assert bd_target is not None
                self._a_perm_blocks = tuple(
                    None if ap is None else tuple(
                        (
                            ro := self._tgt_par_indices[sum(
                                1 << a
                                for a, sa in enumerate(bd_target.perm_list[i])
                                if (pin >> sa) & 1
                            )],
                            ci,
                            np.ascontiguousarray(
                                np.asarray(ap, self.dtype)[np.ix_(ro, ci)].T
                            ),
                        )
                        for pin in range(8)
                        if (ci := self._tgt_par_indices[pin]).size
                    )
                    for i, ap in enumerate(bd_target.A_Q_by_perm)
                )
        else:
            self._tgt_refl_signs = np.zeros((8, 0), np.float64)
            self._tgt_par_indices, self._a_perm_blocks = (), ()
        self._offset_meta = {
            d: _sym._decode_orbit_b_code(d) for d in _tp.ALL_NONSELF_OFFSETS_3D
        }
        self._offsets_by_orbit = tuple(
            tuple(
                d for d in _tp.ALL_NONSELF_OFFSETS_3D if self._offset_meta[d][0] == i
            )
            for i in range(3)
        )
        self._offset_node_perm = (
            {
                d: _orb.b_code_node_permutation(m[1], self.quad_order, 3)
                for d, m in self._offset_meta.items()
            }
            if self.config.factoring_mode in ("exact_orbit", "dense_orbit") else {}
        )

    def _resolve_offset(
        self, delta: tuple[int, int, int]
    ) -> tuple[_tp._CanonicalOrbitFactor, int, int, np.ndarray | None]:
        """Resolve *delta* to ``(orbit_factor, perm_idx, refl, node_perm|None)``."""
        d = (int(delta[0]), int(delta[1]), int(delta[2]))
        if (
            d not in self._offset_meta
            and max(abs(c) for c in d) == 4
            and all(c % 4 == 0 for c in d)
        ):
            d = (d[0] // 4, d[1] // 4, d[2] // 4)
        if d in self._offset_meta:
            oid, _, _, pidx, refl = self._offset_meta[d]
            nperm = (
                None if self.config.factoring_mode == "pde_conforming"
                else self._offset_node_perm[d]
            )
            return self.orbit_factors[oid], pidx, refl, nperm
        if d not in self._cross_size_meta:
            ck, bc, perm, pidx, refl = _sym._decode_quarter_vec_b_code(d)
            if ck not in self.cross_size_factors:
                raise KeyError(f"Cross-size offset {d!r} ({ck!r}) not stored")
            self._cross_size_meta[d] = (
                ck, bc, perm, pidx, refl,
                _orb.b_code_node_permutation(bc, self.quad_order, 3),
            )
        ck, _, _, pidx, refl, nperm = self._cross_size_meta[d]
        return self.cross_size_factors[ck], pidx, refl, nperm

    @classmethod
    def from_canonical_tables(
        cls, config: _tp.List1FactoredConfig, t_self: np.ndarray,
        canonical_neighbors: Mapping[tuple[int, int, int], np.ndarray], *,
        cross_size_canonical: Mapping[tuple[int, int, int], np.ndarray]
        | None = None,
    ) -> List1FactoredTable:
        """Factor pre-built canonical 3D List 1 blocks into a factored table."""
        q, h = int(config.quad_order), float(config.box_extent)
        n_q = q**3
        kind, pv, sig, dt = _tp._validate_kernel_and_param(
            config.kernel, config.param
        )
        sig_h = sig * (h * h)

        def _chk(m: np.ndarray, lbl: str) -> np.ndarray:
            a = np.ascontiguousarray(m, dtype=dt)
            if a.shape != (n_q, n_q):
                raise ValueError(f"{lbl} shape {a.shape} != {(n_q, n_q)}")
            return a

        t_self_a = _chk(t_self, "t_self")
        canon_m = [
            _chk(canonical_neighbors[d], f"canonical_neighbors[{d!r}]")
            for d in _tp.CANONICAL_NONSELF_OFFSETS_3D
        ]
        from volumential.fmm.pde_conforming import basis as _b

        pts_c, _, w3, v_1d, c_1d = _tp._unit_box_gl_grid_3d(q)
        modes_src = _b.select_chebyshev_mode_indices(3, q, "max")
        if config.strip_muted:
            p_act, r_act, p_mut, u_m = _b._strip_muted_bubbles_basis(
                3, modes_src, pts_c.T, sigma_hat=sig_h
            )
            u_mut_0 = u_m[(0, 0, 0)]
        else:
            p_act = r_act = np.eye(n_q, dtype=np.float64)
            p_mut, u_mut_0 = np.zeros((0, n_q)), np.zeros((n_q, 0))
        act_cols = np.asarray(
            [
                int(np.flatnonzero(np.abs(r_act[:, j]) > 1e-14)[0])
                for j in range(r_act.shape[1])
            ],
            dtype=np.int32,
        )
        src_par, src_pg, is_sd = _b.build_bd_source_mode_maps(
            [modes_src[int(i)] for i in act_cols], 3
        )
        if not is_sd:
            raise RuntimeError("Active source modes lost S_3 invariance")
        v_t = np.ascontiguousarray(v_1d.T, dtype=np.float64)
        c_v3 = [
            np.ascontiguousarray(_sym._apply_separable_3d(m, v_t), dt)
            for m in canon_m
        ]
        cs_v3 = {
            (int(k[0]), int(k[1]), int(k[2])): np.ascontiguousarray(
                _sym._apply_separable_3d(_chk(m, f"cross[{k!r}]"), v_t), dt
            )
            for k, m in (cross_size_canonical or {}).items()
        }
        if config.strip_muted and p_mut.shape[0] > 0:
            am = np.zeros(n_q, dtype=bool)
            am[act_cols] = True
            mc = np.flatnonzero(~am)
            p_am = np.ascontiguousarray(p_act[:, mc], dtype=dt)
            mrel = max(
                (
                    float(np.linalg.norm(t[:, mc] - t[:, act_cols] @ p_am))
                    / max(float(np.linalg.norm(t)), 1.0e-300)
                    for t in (*c_v3, *cs_v3.values())
                ),
                default=0.0,
            )
            if mrel > 1.0e-12:
                warnings.warn(
                    f"strip_muted=True discarded muted-mode energy "
                    f"(rel {mrel:.3e} > 1e-12) for kernel={config.kernel!r}.",
                    UserWarning, stacklevel=2,
                )
        oct_f, oct_nidx, oct_psgn = _b._octant_host_tables(3, q)
        is_pde = config.factoring_mode == "pde_conforming"
        is_dense = config.factoring_mode == "dense_orbit"
        bd_t = u_oct = s_raw = s_res = s_weyl = None
        if is_pde:
            hd = (
                _tp._default_harm_deg_3d(q)
                if config.harm_deg is None else int(config.harm_deg)
            )
            bd_t = _b.build_bd_equivariant_target_basis(
                _sym._eval_3d_pde_conforming_basis(pts_c, hd, kind, pv, h),
                w3, q, 3, _tp._solid_harmonic_axis_parities_3d(hd),
            )
            if not bd_t.is_sd_equivariant:
                raise RuntimeError("PDE target basis failed S_3 equivariance")
            p_q = np.ascontiguousarray(bd_t.P_Q, dtype=dt)
            q_h = np.ascontiguousarray(bd_t.Q_H, dtype=dt)
            q_par = np.asarray(bd_t.q_par, dtype=np.int32)
            u_oct = tuple(
                np.ascontiguousarray(q_h[oct_f, :][:, np.flatnonzero(q_par == p)])
                for p in range(8)
            )
            s_up = (h * h) * _b._build_particular_solver_derivatives(
                3, modes_src, pts_c.T, sigma_hat=sig_h
            )[(0, 0, 0)]
            s_raw = np.ascontiguousarray(
                _b._whole_density_particular_operator(
                    s_up, r_act, p_act, (h * h) * u_mut_0, p_mut, q_h, p_q
                ),
                dtype=dt,
            )
            t_sv = np.ascontiguousarray(
                _sym._apply_separable_3d(t_self_a, v_t)[:, act_cols], dt
            ) - np.ascontiguousarray(s_up @ r_act, dt)
            s_res = _sym._build_parity_blocked_self_core(
                np.ascontiguousarray(_tp._parallel_matmul(p_q, t_sv), dt),
                src_par, q_par,
            )
            omats = [
                np.ascontiguousarray(
                    _tp._parallel_matmul(
                        p_q, np.ascontiguousarray(t[:, act_cols], dt)
                    ),
                    dt,
                )
                for t in c_v3
            ]
        else:
            omats = [
                t if is_dense else np.ascontiguousarray(t[:, act_cols], dt)
                for t in c_v3
            ]
            rr, r2r, r2s, sp = _sym._orbit_row_representatives_3d(q, (0, 0, 0))
            s_weyl = _sym._WeylCompressedSelf(
                rr, r2r, r2s, tuple(sp),
                np.ascontiguousarray(t_self_a[rr, :], dt),
            )
        obj = object.__new__(cls)
        obj.__dict__.update(
            config=config, dtype=dt, quad_order=q, n_q=n_q,
            v_cheb_1d=v_1d, c_gl_to_cheb_1d=c_1d, act_col_indices=act_cols,
            n_src_active=int(r_act.shape[1]), n_muted_removed=int(p_mut.shape[0]),
            src_par=src_par, src_perm_gather=src_pg,
            orbit_factors=tuple(
                _make_orbit_factor(
                    i, cn, cd, om, tol=None if is_dense else config.svd_tol,
                    rank_ratio=config.svd_rank_ratio if is_pde else 1.0,
                    force_svd=not is_pde,
                )
                for i, (cn, cd, om) in enumerate(zip(
                    _tp.CANONICAL_ORBIT_NAMES_3D,
                    _tp.CANONICAL_NONSELF_OFFSETS_3D, omats, strict=True,
                ))
            ),
            cross_size_factors={
                k: _make_orbit_factor(
                    3 + i, f"cross_{k}", k,
                    t if is_dense else np.ascontiguousarray(t[:, act_cols], dt),
                    tol=None if is_dense else config.svd_tol,
                    rank_ratio=1.0, force_svd=True,
                )
                for i, (k, t) in enumerate(cs_v3.items())
            },
            _u_oct_by_par=u_oct, _oct_node_idx=oct_nidx, _oct_par_signs=oct_psgn,
            _self_residual_core=s_res, _self_weyl=s_weyl,
            _cross_size_meta={}, _grid_folds={},
            n_tgt_modes=int(bd_t.n_orth) if bd_t is not None else n_q,
            tgt_par=(
                np.asarray(bd_t.q_par, dtype=np.int32)
                if bd_t is not None else np.zeros(0, dtype=np.int32)
            ),
        )
        obj._init_derived_tables(a_perm_blocks=None, bd_target=bd_t)
        cp = np.empty(n_q, dtype=np.int32)
        for p, idx in enumerate(obj._cheb_par_indices):
            cp[idx] = p
        mc, pa = obj._mut_col_indices, np.ascontiguousarray(p_act, np.float64)
        obj._p_act_mut_blocks = tuple(
            (
                ar := np.flatnonzero(src_par == p).astype(np.int32),
                mp := mc[cp[mc] == p],
                np.ascontiguousarray(pa[np.ix_(ar, mp)]),
            )
            for p in range(8)
        )
        obj._s_raw_oct_by_par = (
            tuple(
                np.ascontiguousarray(s_raw[oct_f, :][:, obj._cheb_par_indices[p]])
                for p in range(8)
            )
            if s_raw is not None else None
        )
        return obj

    @property
    def u_pde(self) -> np.ndarray | None:
        """Shared :math:`L^2(w)`-orthonormal PDE target basis ``(q^3, M_tgt)``."""
        return (
            None if self._u_oct_by_par is None
            else self._unfold_octant_blocks(
                self._u_oct_by_par, self._tgt_par_indices
            )
        )

    @property
    def p_pde(self) -> np.ndarray | None:
        """Shared :math:`L^2(w)`-orthogonal PDE projector ``(M_tgt, q^3)``."""
        u = self.u_pde
        return None if u is None else np.ascontiguousarray(
            u.conj().T * _tp._unit_box_gl_grid_3d(self.quad_order)[2][None, :]
        )

    @property
    def p_act(self) -> np.ndarray:
        """Oblique projector ``(M_src, q^3)`` of Chebyshev on active modes."""
        out = np.zeros((self.n_src_active, self.n_q), dtype=np.float64)
        out[np.arange(self.n_src_active), self.act_col_indices] = 1.0
        for ar, mc, blk in self._p_act_mut_blocks:
            out[np.ix_(ar, mc)] = blk
        return out

    def _unfold_octant_blocks(
        self, blocks: Sequence[np.ndarray], columns: Sequence[np.ndarray]
    ) -> np.ndarray:
        """Return the dense nodal matrix of 8 parity blocks on the octant."""
        assert self._oct_par_signs is not None and self._oct_node_idx is not None
        out = np.zeros((self.n_q, sum(c.size for c in columns)), dtype=self.dtype)
        for p, (blk, cols) in enumerate(zip(blocks, columns, strict=True)):
            out[:, cols] = (
                self._oct_par_signs[:, p : p + 1] * blk[self._oct_node_idx, :]
            )
        return out

    def encode_source_boxes(
        self, f_boxes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode nodal source boxes ``(..., q^3)`` into ``(src_act, cheb_raw)``."""
        f_arr = np.asarray(f_boxes)
        if f_arr.shape[-1] != self.n_q:
            raise ValueError(f"Expected trailing axis {self.n_q}, got {f_arr.shape}")
        lead = f_arr.shape[:-1]
        cheb_raw = _sym._apply_separable_3d(f_arr, self.c_gl_to_cheb_1d)
        if self.n_muted_removed == 0:
            return cheb_raw, cheb_raw
        c_f = cheb_raw.reshape(-1, self.n_q)
        s_act = np.ascontiguousarray(c_f[:, self.act_col_indices])
        for ar, mc, blk in self._p_act_mut_blocks:
            if ar.size and mc.size:
                s_act[:, ar] += (
                    c_f[:, mc] @ blk.T
                    if c_f.shape[0] * ar.size * mc.size < 2_000_000
                    else _tp._parallel_matmul(c_f[:, mc], blk.T)
                )
        return s_act.reshape(*lead, self.n_src_active), cheb_raw

    def decode_target_modes(
        self, u_modes: np.ndarray, *, cheb_self: np.ndarray | None = None
    ) -> np.ndarray:
        """Lift accumulated PDE target modes ``(..., M_tgt)`` to ``(..., q^3)``."""
        if self._u_oct_by_par is None:
            raise RuntimeError("decode_target_modes needs pde_conforming mode")
        lead, n_o = u_modes.shape[:-1], int(self._u_oct_by_par[0].shape[0])
        out_dt = np.result_type(u_modes.dtype, self.dtype)
        u_f = u_modes.reshape(-1, self.n_tgt_modes)
        n_b = u_f.shape[0]
        c_f = cheb_self.reshape(n_b, self.n_q) if cheb_self is not None else None
        o_stk = np.zeros((8, n_b, n_o), dtype=out_dt)
        for p in range(8):
            if (cp := self._tgt_par_indices[p]).size:
                o_stk[p] = u_f[:, cp] @ self._u_oct_by_par[p].T
            if (
                c_f is not None
                and self._s_raw_oct_by_par is not None
                and (cc := self._cheb_par_indices[p]).size
            ):
                o_stk[p] += c_f[:, cc] @ self._s_raw_oct_by_par[p].T
        if self.quad_order % 2 == 0:
            q, qh = self.quad_order, self.quad_order // 2
            h8 = parity_sign(np.arange(8)[:, None], np.arange(8)[None, :])
            walsh = (h8 @ o_stk.reshape(8, -1)).reshape(8, n_b, qh, qh, qh)
            out4 = np.empty((n_b, q, q, q), dtype=out_dt)
            for r in range(8):
                sl = tuple(
                    slice(qh - 1, None, -1) if (r >> a & 1) else slice(qh, None)
                    for a in range(3)
                )
                out4[(slice(None), *sl)] = walsh[r]
            return np.ascontiguousarray(out4.reshape(*lead, self.n_q), out_dt)
        assert self._oct_par_signs is not None and self._oct_node_idx is not None
        out = np.zeros((n_b, self.n_q), dtype=out_dt)
        for p in range(8):
            out += o_stk[p][:, self._oct_node_idx] * self._oct_par_signs[None, :, p]
        return np.ascontiguousarray(out.reshape(*lead, self.n_q), out_dt)

    def _transform_src_modes_for_b3(
        self, src_act: np.ndarray, perm_idx: int, refl_mask: int
    ) -> np.ndarray:
        """Apply :math:`B_3` element ``(perm_idx, refl_mask)`` to source modes."""
        x = src_act[..., self.src_perm_gather[perm_idx]]
        return x * self._src_refl_signs[refl_mask] if refl_mask else x

    def _transform_tgt_modes_for_b3(
        self, tgt_modes: np.ndarray, perm_idx: int, refl_mask: int
    ) -> np.ndarray:
        """Apply :math:`B_3` target action ``A_pi @ D_r`` in parity blocks."""
        y = tgt_modes * self._tgt_refl_signs[refl_mask] if refl_mask else tgt_modes
        blocks_pi = self._a_perm_blocks[perm_idx]
        if blocks_pi is None:
            return y
        yf = y.reshape(-1, self.n_tgt_modes)
        out = np.empty_like(yf)
        for ro, ci, bt in blocks_pi:
            out[:, ro] = yf[:, ci] @ bt
        return out.reshape(*y.shape[:-1], self.n_tgt_modes)

    def apply_neighbor_modes(
        self, delta: tuple[int, int, int], src_act: np.ndarray
    ) -> np.ndarray:
        """Apply non-self List 1 neighbor *delta* to source modes ``(..., M_s)``."""
        orb, pidx, refl, nperm = self._resolve_offset(delta)
        yc = orb.apply(self._transform_src_modes_for_b3(src_act, pidx, refl))
        return (
            self._transform_tgt_modes_for_b3(yc, pidx, refl)
            if nperm is None else yc[..., nperm]
        )

    def reconstruct_neighbor_matrix(
        self, delta: tuple[int, int, int]
    ) -> np.ndarray:
        """Reconstruct the ``(q^3, q^3)`` nodal interaction matrix for *delta*."""
        orb, pidx, refl, nperm = self._resolve_offset(delta)
        core = orb.materialize_core()
        inv_g = np.argsort(self.src_perm_gather[pidx])
        sgn = self._src_refl_signs[refl]
        if nperm is None:
            assert self.u_pde is not None
            cd = self._transform_tgt_modes_for_b3(
                (core[:, inv_g] * sgn[None, inv_g]).T, pidx, refl
            ).T
            tc = np.ascontiguousarray((self.u_pde @ cd) @ self.p_act, self.dtype)
        else:
            ad = core[nperm, :][:, inv_g] * sgn[None, inv_g]
            tc = np.ascontiguousarray(
                ad if self.n_muted_removed == 0 else ad @ self.p_act, self.dtype
            )
        return _sym._apply_separable_3d(tc, self.c_gl_to_cheb_1d.T)

    def reconstruct_self_matrix(self) -> np.ndarray:
        """Reconstruct the ``(q^3, q^3)`` self-interaction matrix."""
        if self.config.factoring_mode in ("exact_orbit", "dense_orbit"):
            assert self._self_weyl is not None
            return self._self_weyl.reconstruct_dense()
        assert (
            self.u_pde is not None
            and self._self_residual_core is not None
            and self._s_raw_oct_by_par is not None
        )
        s_raw = self._unfold_octant_blocks(
            self._s_raw_oct_by_par, self._cheb_par_indices
        )
        tc = s_raw + (
            self.u_pde @ self._self_residual_core.materialize_dense()
        ) @ self.p_act
        return _sym._apply_separable_3d(
            np.ascontiguousarray(tc, self.dtype), self.c_gl_to_cheb_1d.T
        )

    def apply_stencil_27(
        self, f_stencil: Mapping[tuple[int, int, int], np.ndarray] | np.ndarray
    ) -> np.ndarray:
        """Evaluate the full 27-box List 1 potential on the center target box."""
        if isinstance(f_stencil, Mapping):
            offs = [(int(o[0]), int(o[1]), int(o[2])) for o in f_stencil]
            f_stk = np.stack([np.asarray(f_stencil[o]) for o in f_stencil], axis=0)
        else:
            arr = np.asarray(f_stencil)
            if arr.shape != (3, 3, 3, self.n_q):
                raise ValueError(f"Expected (3, 3, 3, {self.n_q}), got {arr.shape}")
            offs = [
                (-x, -y, -z)
                for x in (-1, 0, 1)
                for y in (-1, 0, 1)
                for z in (-1, 0, 1)
            ]
            f_stk = arr.reshape(27, self.n_q)
        s_act, cheb = self.encode_source_boxes(f_stk)
        imap = {d: i for i, d in enumerate(offs)}
        out_dt = np.result_type(f_stk.dtype, self.dtype)
        is_pde = self.config.factoring_mode == "pde_conforming"
        acc = np.zeros(self.n_tgt_modes if is_pde else self.n_q, dtype=out_dt)
        c_self = None
        if (0, 0, 0) in imap:
            i0 = imap[(0, 0, 0)]
            if is_pde:
                assert self._self_residual_core is not None
                c_self = cheb[i0]
                acc = acc + self._self_residual_core.apply(s_act[i0])
            else:
                assert self._self_weyl is not None
                acc = acc + self._self_weyl.apply(f_stk[i0 : i0 + 1])[0]
        for d, idx in imap.items():
            if d != (0, 0, 0):
                acc = acc + self.apply_neighbor_modes(d, s_act[idx])
        return self.decode_target_modes(acc, cheb_self=c_self) if is_pde else acc

    def apply_grid(
        self, f_grid: np.ndarray, *, periodic: bool = False,
        list1_fold: List1Fold | None = None,
    ) -> np.ndarray:
        """Apply the 3D List 1 operator to a uniform ``(nx, ny, nz, q^3)`` grid."""
        with single_thread_blas():
            return self._apply_grid_body(
                f_grid, periodic=periodic, list1_fold=list1_fold
            )

    def _apply_grid_body(
        self, f_grid: np.ndarray, *, periodic: bool = False,
        list1_fold: List1Fold | None = None,
    ) -> np.ndarray:
        """Inner body of :meth:`apply_grid` run under single-threaded BLAS."""
        arr = np.asarray(f_grid)
        if arr.ndim != 4 or arr.shape[3] != self.n_q:
            raise ValueError(f"Expected (nx, ny, nz, {self.n_q}), got {arr.shape}")
        dims, out_dt = arr.shape[:3], np.result_type(arr.dtype, self.dtype)
        s_act, cheb_raw = self.encode_source_boxes(arr)
        is_pde = self.config.factoring_mode == "pde_conforming"
        f_opt = self.config.list1_fold if list1_fold is None else list1_fold
        use_fold = folds_uniform_grid(
            f_opt, quad_order=self.quad_order, n_boxes=dims[0] * dims[1] * dims[2]
        )
        if arr.size and use_fold:
            u_f = self.apply_folded_grid_modes(s_act, cheb_raw, periodic=periodic)
            if is_pde:
                u_f = self.decode_target_modes(u_f, cheb_self=cheb_raw)
            return np.ascontiguousarray(u_f, dtype=out_dt)
        if is_pde:
            assert self._self_residual_core is not None
            acc = self._self_residual_core.apply(s_act).astype(out_dt, copy=True)
        else:
            assert self._self_weyl is not None
            acc = self._self_weyl.apply(arr.reshape(-1, self.n_q)).reshape(
                *dims, self.n_q
            ).astype(out_dt, copy=True)
        for oid in range(3):
            chunks, meta = [], []
            for delta in self._offsets_by_orbit[oid]:
                _, _, _, pidx, refl = self._offset_meta[delta]
                if periodic:
                    sub, t_sl, shp = np.roll(s_act, delta, (0, 1, 2)), None, dims
                else:
                    s_sl = tuple(
                        slice(max(0, -c), n + min(0, -c))
                        for c, n in zip(delta, dims, strict=True)
                    )
                    sub = s_act[(*s_sl, slice(None))]
                    if sub.size == 0:
                        continue
                    t_sl = tuple(
                        slice(max(0, c), n + min(0, c))
                        for c, n in zip(delta, dims, strict=True)
                    )
                    shp = sub.shape[:3]
                chunks.append(self._transform_src_modes_for_b3(
                    sub.reshape(-1, self.n_src_active), pidx, refl
                ))
                meta.append((delta, t_sl, shp, pidx, refl))
            if not chunks:
                continue
            y_all = self.orbit_factors[oid].apply(
                np.ascontiguousarray(np.vstack(chunks))
            )
            off = 0
            for delta, t_sl, shp, pidx, refl in meta:
                cnt = shp[0] * shp[1] * shp[2]
                yc = y_all[off : off + cnt]
                off += cnt
                ys = (
                    self._transform_tgt_modes_for_b3(yc, pidx, refl).reshape(
                        *shp, self.n_tgt_modes
                    )
                    if is_pde
                    else yc[:, self._offset_node_perm[delta]].reshape(*shp, self.n_q)
                )
                if t_sl is None:
                    acc += ys
                else:
                    acc[(*t_sl, slice(None))] += ys
        return self.decode_target_modes(acc, cheb_self=cheb_raw) if is_pde else acc

    def apply_folded_grid_modes(
        self, src_act: np.ndarray, cheb_raw: np.ndarray, *, periodic: bool = False
    ) -> np.ndarray:
        """Apply folded List 1 to the output of :meth:`encode_source_boxes`."""
        from volumential.fmm._list1_grid_fold import get_grid_fold

        return get_grid_fold(self, src_act.shape[:3], periodic).apply(
            src_act, cheb_raw
        )

    def dense_block_to_modal(
        self,
        mat: np.ndarray,
        *,
        qtr_vec: tuple[int, int, int] | None = None,
        symmetrize: bool = False,
        dtype: Any | None = None,
    ) -> np.ndarray:
        """Transform a dense ``(q^3, q^3)`` nodal block into modal fold layout.

        The output matches this table's active source modes and target layout
        (PDE target modes in ``pde_conforming`` mode, or octant-parity rows in
        ``exact_orbit`` / ``dense_orbit`` mode), ready for
        :meth:`~volumential.fmm.list1_fold.List1FoldPlan.pack_matrices` or
        :meth:`~volumential.fmm.list1_fold.List1FoldPlan.combine_packed_tables`.
        """
        arr = np.asarray(mat)
        if arr.shape != (self.n_q, self.n_q):
            raise ValueError(
                f"expected shape {(self.n_q, self.n_q)}, got {arr.shape}"
            )
        dt = self.dtype if dtype is None else np.dtype(dtype)
        blk = np.ascontiguousarray(arr, dtype=dt)
        if symmetrize:
            if qtr_vec is None:
                raise ValueError("qtr_vec is required when symmetrize=True")
            from volumential.fmm._list1_graded_fold import symmetrize_list1_block_3d

            blk = symmetrize_list1_block_3d(blk, self.quad_order, qtr_vec)
        v_t = np.ascontiguousarray(self.v_cheb_1d.T, dtype=np.float64)
        cheb_src = np.ascontiguousarray(_sym._apply_separable_3d(blk, v_t), dt)
        if self.n_muted_removed > 0:
            cheb_src = np.ascontiguousarray(cheb_src[:, self.act_col_indices], dt)
        if self.config.factoring_mode == "pde_conforming":
            p_pde = self.p_pde
            assert p_pde is not None
            return np.ascontiguousarray(
                _tp._parallel_matmul(np.ascontiguousarray(p_pde, dt), cheb_src).T,
                dt,
            )
        from volumential.fmm._list1_grid_fold import _OctantRows

        return _OctantRows(self.quad_order).fold(cheb_src.T).astype(dt, copy=False)

    def __getstate__(self) -> dict[str, Any]:
        """Leave out cached folded plans before pickling."""
        return {**self.__dict__, "_grid_folds": {}}

    def memory_report(self) -> _tp.MemoryReport:
        """Return exact byte-level storage and compression ratios vs dense."""
        d1 = self.n_q * self.n_q * int(self.dtype.itemsize)
        d26, d27 = 26 * d1, 27 * d1
        cb = sum(o.nbytes for o in self.orbit_factors) + sum(
            o.nbytes for o in self.cross_size_factors.values()
        )
        sh = int(self.v_cheb_1d.nbytes + self.c_gl_to_cheb_1d.nbytes) + sum(
            int(b.nbytes) for _, _, b in self._p_act_mut_blocks
        )
        if self.config.factoring_mode == "pde_conforming":
            assert (
                self._self_residual_core is not None
                and self._u_oct_by_par is not None
                and self._s_raw_oct_by_par is not None
            )
            sb = self._self_residual_core.nbytes
            sh += (
                sum(int(u.nbytes) for u in self._u_oct_by_par)
                + sum(int(s.nbytes) for s in self._s_raw_oct_by_par)
                + sum(
                    int(b.nbytes) for bs in self._a_perm_blocks
                    if bs is not None for _, _, b in bs
                )
            )
        else:
            assert self._self_weyl is not None
            sb = self._self_weyl.nbytes
        tb = cb + sb + sh
        return _tp.MemoryReport(
            self.quad_order, self.n_q, self.n_src_active, self.n_muted_removed,
            self.n_tgt_modes, tuple(o.rank for o in self.orbit_factors),  # type: ignore[arg-type]
            d26, d27, cb, sb, sh, tb, d26 / max(cb, 1), d27 / max(tb, 1),
            retained_bytes(self._grid_folds),
            sum(_CROSS_SIZE_ORBIT_SIZES.get(k, 0) for k in self.cross_size_factors),
        )

    def to_projected_payload(self) -> Any:
        """Pack this factored table into a cached ``ProjectedTablePayload``."""
        return _pack_projected_payload(self)

    @classmethod
    def from_projected_payload(
        cls, config: _tp.List1FactoredConfig, payload: Any
    ) -> List1FactoredTable:
        """Reconstruct a :class:`List1FactoredTable` from a cached payload."""
        return _unpack_projected_payload(cls, config, payload)


def build_list1_factored_table(
    config: _tp.List1FactoredConfig,
) -> List1FactoredTable:
    """Build a factored :math:`O(q^4)` 3D List 1 table directly from *config*."""
    t_self, canon = _sym.build_canonical_dense_list1_tables(
        config.quad_order, kernel=config.kernel, param=config.param,
        box_extent=config.box_extent,
    )
    return List1FactoredTable.from_canonical_tables(config, t_self, canon)


def factor_near_field_table(
    table: Any, *, kernel: _tp.KernelKind = "laplace", param: float = 0.0,
    factoring_mode: _tp.FactoringMode = "pde_conforming",
    harm_deg: int | None = None, strip_muted: bool = True,
    svd_tol: float | None = 1.0e-13, include_cross_size: bool = True,
    symmetrize: bool = True,
) -> List1FactoredTable:
    """Factor a 3D ``NearFieldInteractionTable`` into a factored table."""
    if int(table.dim) != 3:
        raise ValueError(
            f"factor_near_field_table requires dim=3, got {table.dim!r}"
        )
    q, h = int(table.quad_order), float(table.source_box_extent)
    n_q = q**3
    c2t = _tp._canonical_gl_node_map(table, q)
    emap, raw = _orb.reduced_entry_map(table), np.asarray(table.data)
    from volumential.fmm._list1_graded_fold import symmetrize_list1_block_3d

    def _cid(qvec: tuple[int, int, int]) -> int:
        try:
            enc = int(table.case_encode(qvec))
        except Exception:
            return -1
        return (
            int(table.case_indices[enc])
            if 0 <= enc < len(table.case_indices) else -1
        )

    def _extract(qvec: tuple[int, int, int]) -> np.ndarray:
        cid = _cid(qvec)
        if cid < 0:
            raise ValueError(f"Case vector {qvec!r} not present in table gallery")
        fids = np.arange(cid * n_q * n_q, (cid + 1) * n_q * n_q, dtype=np.int64)
        if emap is not None:
            pos, sgn = emap.positions_and_signs(fids)
            vals = raw[pos] * sgn
        else:
            vals = raw[fids]
        mat = np.ascontiguousarray(vals.reshape(n_q, n_q).T[np.ix_(c2t, c2t)])
        return symmetrize_list1_block_3d(mat, q, qvec) if symmetrize else mat

    t_self = _extract((0, 0, 0))
    canon = {
        (-1, 0, 0): _extract((-4, 0, 0)),
        (-1, -1, 0): _extract((-4, -4, 0)),
        (-1, -1, -1): _extract((-4, -4, -4)),
    }
    cross = (
        {
            k: _extract(k)
            for k in _tp.CANONICAL_CROSS_SIZE_QUARTER_VECS_3D if _cid(k) >= 0
        }
        if include_cross_size else {}
    )
    if (cvecs := getattr(table, "interaction_case_vecs", None)) is not None:
        cov = {(-4, 0, 0), (-4, -4, 0), (-4, -4, -4), *cross}
        dropped = sum(
            1 for v in cvecs
            if (vt := (int(v[0]), int(v[1]), int(v[2]))) != (0, 0, 0)
            and tuple(int(c) for c in _orb.offset_vec_to_canonical_orbit(vt)[0])
            not in cov
        )
        if dropped > 0:
            warnings.warn(
                f"factor_near_field_table did not convert {dropped} case vector(s) "
                f"(include_cross_size={include_cross_size!r}).",
                UserWarning, stacklevel=2,
            )
    cfg = _tp.List1FactoredConfig(
        quad_order=q, kernel=kernel, param=param, box_extent=h,
        factoring_mode=factoring_mode, harm_deg=harm_deg,
        strip_muted=strip_muted, svd_tol=svd_tol,
    )
    return List1FactoredTable.from_canonical_tables(
        cfg, t_self, canon, cross_size_canonical=cross or None
    )
