# SPDX-License-Identifier: MIT
"""Exact folded List 1 apply for plain dense tables on 3D graded trees."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from itertools import permutations
from typing import Any

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._array_memory import retained_bytes
from volumential.fmm._list1_grid_fold import (
    _get_c_runner,
    _OctantRows,
    _WalshButterflyHelper,
)
from volumential.fmm.list1_factored_table._symmetry import (
    _apply_separable_3d,
    _stabilizer_b_codes_3d,
)
from volumential.fmm.list1_factored_table._types import (
    _canonical_gl_node_map,
    _unit_box_gl_grid_3d,
)
from volumential.fmm.list1_fold import FoldPattern, List1FoldPlan
from volumential.tables import orbits as _orb


@lru_cache(maxsize=64)
def _stabilizer_node_perms_3d(
    q: int, v: tuple[int, int, int]
) -> tuple[np.ndarray, ...]:
    """Return all node permutations in :math:`B_3` stabilizing *v*."""
    return tuple(
        np.ascontiguousarray(_orb.b_code_node_permutation(c, q, 3), dtype=np.int64)
        for c in _stabilizer_b_codes_3d(v)
    )


def symmetrize_list1_block_3d(
    mat: np.ndarray, quad_order: int, qtr_vec: tuple[int, int, int]
) -> np.ndarray:
    """Average a ``(q^3, q^3)`` 3D List 1 block over its :math:`B_3` stabilizer."""
    q, v = int(quad_order), (int(qtr_vec[0]), int(qtr_vec[1]), int(qtr_vec[2]))
    if v == (0, 0, 0):
        cur = np.asarray(mat).reshape(q, q, q, q, q, q)
        cur = 0.5 * (cur + cur[::-1, :, :, ::-1, :, :])
        cur = 0.5 * (cur + cur[:, ::-1, :, :, ::-1, :])
        cur = 0.5 * (cur + cur[:, :, ::-1, :, :, ::-1])
        acc = np.zeros_like(cur)
        for p0, p1, p2 in permutations(range(3)):
            acc += cur.transpose(p0, p1, p2, p0 + 3, p1 + 3, p2 + 3)
        return np.ascontiguousarray((acc * (1.0 / 6.0)).reshape(q**3, q**3))
    perms = _stabilizer_node_perms_3d(q, v)
    if len(perms) <= 1:
        return np.ascontiguousarray(mat)
    acc2 = np.zeros_like(mat)
    for p in perms:
        acc2 += mat[np.ix_(p, p)]
    return np.ascontiguousarray(acc2 * (1.0 / float(len(perms))))


class _GlChebShell:
    """Kernel-independent 3D Gauss--Legendre <-> Chebyshev + octant basis."""

    def __init__(self, quad_order: int) -> None:
        from volumential.fmm.pde_conforming.basis import (
            _mode_parity,
            select_chebyshev_mode_indices,
        )

        self.quad_order, self.n_q = int(quad_order), int(quad_order) ** 3
        _, _, _, v_1d, c_1d = _unit_box_gl_grid_3d(self.quad_order)
        self.v_cheb_1d_t = np.ascontiguousarray(v_1d.T, dtype=np.float64)
        self.c_gl_to_cheb_1d = np.ascontiguousarray(c_1d, dtype=np.float64)
        self.rows = _OctantRows(self.quad_order)
        modes = select_chebyshev_mode_indices(3, self.quad_order, "max")
        self.cheb_par = np.asarray([_mode_parity(m) for m in modes], dtype=np.int64)

    def modal_fold(self, mat_target_src: np.ndarray) -> np.ndarray:
        """Transform ``(target, source)`` nodal block to ``(cheb, oct_row)``."""
        return self.rows.fold(
            _apply_separable_3d(mat_target_src, self.v_cheb_1d_t).T
        )


@lru_cache(maxsize=16)
def _gl_cheb_shell(quad_order: int) -> _GlChebShell:
    """Return cached :class:`_GlChebShell` for *quad_order*."""
    return _GlChebShell(int(quad_order))


def modal_fold_parities_3d(quad_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(src_parity, tgt_parity)`` for 3D modal-folded List 1 blocks."""
    shell = _gl_cheb_shell(int(quad_order))
    return shell.cheb_par.copy(), shell.rows.parity.copy()


def modal_fold_list1_block_3d(
    mat: np.ndarray,
    quad_order: int,
    *,
    qtr_vec: tuple[int, int, int] | None = None,
    symmetrize: bool = False,
    dtype: Any | None = None,
) -> np.ndarray:
    """Transform a dense ``(q^3, q^3)`` nodal block into a modal fold matrix.

    The returned array has shape ``(q^3, n_oct_rows)`` and is ready for
    :meth:`~volumential.fmm.list1_fold.List1FoldPlan.pack_matrices` or
    :meth:`~volumential.fmm.list1_fold.List1FoldPlan.combine_packed_tables`.
    """
    q = int(quad_order)
    n_q = q**3
    arr = np.asarray(mat)
    if arr.shape != (n_q, n_q):
        raise ValueError(f"expected shape {(n_q, n_q)}, got {arr.shape}")
    dt = (
        np.dtype(dtype)
        if dtype is not None
        else (
            arr.dtype if np.issubdtype(arr.dtype, np.inexact)
            else np.dtype(np.float64)
        )
    )
    blk = np.ascontiguousarray(arr, dtype=dt)
    if symmetrize:
        if qtr_vec is None:
            raise ValueError("qtr_vec is required when symmetrize=True")
        blk = symmetrize_list1_block_3d(blk, q, qtr_vec)
    return _gl_cheb_shell(q).modal_fold(blk).astype(dt, copy=False)


def modal_fold_list1_blocks_3d(
    quad_order: int,
    blocks: Sequence[np.ndarray],
    *,
    qtr_vecs: Sequence[tuple[int, int, int] | None] | None = None,
    symmetrize: bool = False,
    dtype: Any | None = None,
) -> tuple[np.ndarray, ...]:
    """Transform dense ``(q^3, q^3)`` blocks into modal matrices for a plan."""
    if qtr_vecs is not None and len(qtr_vecs) != len(blocks):
        raise ValueError(
            f"len(qtr_vecs)={len(qtr_vecs)} != len(blocks)={len(blocks)}"
        )
    vecs: Sequence[tuple[int, int, int] | None] = (
        [None] * len(blocks) if qtr_vecs is None else qtr_vecs
    )
    return tuple(
        modal_fold_list1_block_3d(
            blk, quad_order, qtr_vec=qv, symmetrize=symmetrize, dtype=dtype
        )
        for blk, qv in zip(blocks, vecs, strict=True)
    )


class GradedDenseFold:
    """Exact folded List 1 evaluator for plain dense 3D tables on any 2:1 tree."""

    def __init__(
        self, *, quad_order: int, plan: List1FoldPlan, pattern_keys: tuple[Any, ...],
        box_gather_idx: np.ndarray | None = None,
        target_gather_idx: np.ndarray | None = None,
    ) -> None:
        self.quad_order, self.n_q = int(quad_order), int(quad_order) ** 3
        self.shell, self.plan = _gl_cheb_shell(self.quad_order), plan
        self.pattern_keys = tuple(pattern_keys)
        self.n_sbox, self.n_tbox, self.dtype = plan.n_sbox, plan.n_tbox, plan.dtype
        self.box_gather_idx = box_gather_idx
        self.target_gather_idx = target_gather_idx
        self._bf = _WalshButterflyHelper(self.shell.rows, self.plan, self.n_tbox)

    @property
    def nbytes(self) -> int:
        """Host bytes retained by the plan and index arrays."""
        return retained_bytes(self)

    def transform_dense_blocks(
        self,
        mats: Mapping[Any, np.ndarray] | Sequence[np.ndarray],
        *,
        symmetrize: bool = False,
    ) -> tuple[np.ndarray, ...]:
        """Convert dense ``(q^3, q^3)`` blocks into modal matrices for ``plan``.

        Accepts either a mapping keyed by :attr:`pattern_keys` or a sequence
        aligned with :attr:`pattern_keys`. The returned tuple can be passed
        directly to :meth:`~volumential.fmm.list1_fold.List1FoldPlan.pack_matrices`
        or ``remainder_matrices`` of
        :meth:`~volumential.fmm.list1_fold.List1FoldPlan.combine_packed_tables`.
        """
        if isinstance(mats, Mapping):
            seq = [mats[key] for key in self.pattern_keys]
        else:
            if len(mats) != len(self.pattern_keys):
                raise ValueError(
                    f"expected {len(self.pattern_keys)} blocks, got {len(mats)}"
                )
            seq = list(mats)
        out: list[np.ndarray] = []
        for key, raw in zip(self.pattern_keys, seq, strict=True):
            qv = (
                (int(key[-3]), int(key[-2]), int(key[-1]))
                if symmetrize and isinstance(key, tuple) and len(key) >= 3
                else None
            )
            out.append(
                modal_fold_list1_block_3d(
                    raw, self.quad_order, qtr_vec=qv,
                    symmetrize=(qv is not None), dtype=self.dtype,
                )
            )
        return tuple(out)

    def pack_dense_blocks(
        self,
        mats: Mapping[Any, np.ndarray] | Sequence[np.ndarray],
        *,
        symmetrize: bool = False,
        check_symmetry: bool = True,
    ) -> tuple[np.ndarray, ...]:
        """Transform and pack dense ``(q^3, q^3)`` blocks into panel tables."""
        return self.plan.pack_matrices(
            self.transform_dense_blocks(mats, symmetrize=symmetrize),
            check_symmetry=check_symmetry,
        )

    def combine_packed_tables(
        self,
        coeffs: Sequence[float | complex],
        term_tables: Sequence[Sequence[np.ndarray]],
        *,
        remainder_blocks: (
            Mapping[Any, np.ndarray] | Sequence[np.ndarray] | None
        ) = None,
        remainder_tables: Sequence[np.ndarray] | None = None,
        symmetrize: bool = False,
        check_symmetry: bool = True,
    ) -> None:
        """Update ``self.plan`` in place with packed terms and dense remainders."""
        if remainder_blocks is not None and remainder_tables is not None:
            raise ValueError("pass at most one remainder argument")
        rem_mats = (
            self.transform_dense_blocks(remainder_blocks, symmetrize=symmetrize)
            if remainder_blocks is not None else None
        )
        self.plan.combine_packed_tables(
            coeffs, term_tables, remainder_tables=remainder_tables,
            remainder_matrices=rem_mats, check_symmetry=check_symmetry,
        )

    @classmethod
    def _empty(
        cls, q: int, shell: _GlChebShell, dt: np.dtype[Any], *, n_sbox: int = 0,
        n_tbox: int = 0, box_idx: np.ndarray | None = None,
        tgt_idx: np.ndarray | None = None,
    ) -> GradedDenseFold:
        """Build an empty :class:`GradedDenseFold` with zero patterns."""
        emp = np.zeros((0, q**3), dtype=np.int32)
        plan = List1FoldPlan(
            [], shell.cheb_par, shell.rows.parity, n_sbox=n_sbox,
            n_tbox=n_tbox, dtype=dt,
        )
        return cls(
            quad_order=q, plan=plan, pattern_keys=(),
            box_gather_idx=emp if box_idx is None else box_idx,
            target_gather_idx=emp if tgt_idx is None else tgt_idx,
        )

    @classmethod
    def from_case_matrices(
        cls, quad_order: int, groups: Sequence[tuple[Any, ...]],
        mats: Mapping[Any, np.ndarray], *, n_sbox: int, n_tbox: int | None = None,
        dtype: Any = np.float64, symmetrize: bool = False,
        zero_block_tol: float | None = None,
    ) -> GradedDenseFold:
        """Build from ``(key, tbox, sbox, code[, scale])`` groups and blocks."""
        q, dt = int(quad_order), np.dtype(dtype)
        shell, mcache, pats, keys = _gl_cheb_shell(q), {}, [], []
        for grp in groups:
            if len(grp) not in (4, 5):
                raise ValueError(f"group must have length 4 or 5, got {len(grp)}")
            key, tbox, sbox, code = grp[:4]
            sc = np.ones(len(tbox)) if len(grp) == 4 else grp[4]
            if key not in mcache:
                m = np.ascontiguousarray(mats[key], dtype=dt)
                if symmetrize and isinstance(key, tuple) and len(key) >= 3:
                    m = symmetrize_list1_block_3d(
                        m, q, (int(key[-3]), int(key[-2]), int(key[-1]))
                    )
                mcache[key] = shell.modal_fold(m).astype(dt, copy=False)
            pats.append(FoldPattern(
                mcache[key], np.asarray(tbox, np.int64), np.asarray(sbox, np.int64),
                np.asarray(code, np.int64), np.asarray(sc, np.float64),
            ))
            keys.append(key)
        plan = List1FoldPlan(
            pats, shell.cheb_par, shell.rows.parity, n_sbox=int(n_sbox),
            n_tbox=int(n_sbox if n_tbox is None else n_tbox), dtype=dt,
            zero_block_tol=zero_block_tol,
        )
        return cls(quad_order=q, plan=plan, pattern_keys=tuple(keys))

    @classmethod
    def from_orbit_data(
        cls, *, table0: Any, orbit_data: Any, box_centers: np.ndarray,
        box_levels: np.ndarray, box_target_starts: np.ndarray,
        box_target_counts: np.ndarray, particle_local_ids: np.ndarray,
        target_boxes: np.ndarray, neighbor_source_boxes_starts: np.ndarray,
        neighbor_source_boxes_lists: np.ndarray, root_extent: float,
        table_root_extent: float, table_starting_level: int,
        case_encoding_bias: float, scaling_power: int, per_level_tables: bool,
        dtype: Any | None = None, symmetrize: bool = True,
    ) -> GradedDenseFold | None:
        """Build a :class:`GradedDenseFold` from traversal arrays and orbit data."""
        del case_encoding_bias
        q, n_q = int(table0.quad_order), int(orbit_data.n_q_points)
        if (
            int(orbit_data.dim) != 3
            or np.any(orbit_data.case_sign != 1)
            or q**3 != n_q
        ):
            return None
        c2t, shell = _canonical_gl_node_map(table0, q), _gl_cheb_shell(q)
        dt = np.dtype(
            orbit_data.canonical_matrices.dtype if dtype is None else dtype
        )
        tboxes = np.asarray(target_boxes, np.int32)
        starts = np.asarray(neighbor_source_boxes_starts, np.int64)
        lists = np.asarray(neighbor_source_boxes_lists, np.int32)
        cnts = np.asarray(box_target_counts, np.int32)
        if tboxes.size == 0:
            return cls._empty(q, shell, dt)
        tc = cnts[tboxes]
        if np.any((tc != 0) & (tc != n_q)):
            return None
        ne = tc == n_q
        ne_tb = tboxes[ne]
        n_tb = int(ne_tb.size)
        if n_tb == 0:
            return cls._empty(q, shell, dt)
        if np.all(ne):
            p_t = np.repeat(np.arange(n_tb, dtype=np.int32), np.diff(starts))
            p_s = lists
        else:
            sp = [
                (tp, int(starts[i]), int(starts[i + 1]))
                for tp, i in enumerate(np.flatnonzero(ne))
            ]
            t_p = [np.full(b - a, tp, np.int32) for tp, a, b in sp if b > a]
            s_p = [lists[a:b] for _, a, b in sp if b > a]
            p_t = np.concatenate(t_p) if t_p else np.empty(0, np.int32)
            p_s = np.concatenate(s_p) if s_p else np.empty(0, np.int32)
        if p_s.size:
            sc = cnts[p_s]
            if np.any((sc != 0) & (sc != n_q)):
                return None
            if not np.all(ks := sc == n_q):
                p_t, p_s = p_t[ks], p_s[ks]
        act = np.unique(np.concatenate([ne_tb, p_s]) if p_s.size else ne_tb)
        n_act = int(act.size)
        b2a = np.full(len(box_levels), -1, dtype=np.int32)
        b2a[act] = np.arange(n_act, dtype=np.int32)
        raw_i = (
            np.asarray(box_target_starts, np.int64)[act, None]
            + np.arange(n_q, dtype=np.int64)[None, :]
        )
        lids = np.asarray(particle_local_ids, np.int32)[raw_i]
        if np.array_equal(lids[0], np.arange(n_q, dtype=np.int32)) and np.all(
            lids == lids[0:1]
        ):
            gtbl = np.ascontiguousarray(raw_i, np.int64)
        else:
            gtbl = np.empty((n_act, n_q), np.int64)
            gtbl[np.arange(n_act, dtype=np.int64)[:, None], lids] = raw_i
        ggl = np.ascontiguousarray(gtbl[:, c2t])
        gdt = np.int64 if (ggl.size and int(ggl.max()) >= 2**31) else np.int32
        b_gi = np.ascontiguousarray(ggl, gdt)
        t_gi = np.ascontiguousarray(ggl[b2a[ne_tb]], gdt)
        if p_s.size == 0:
            return cls._empty(
                q, shell, dt, n_sbox=n_act, n_tbox=n_tb, box_idx=b_gi, tgt_idx=t_gi
            )
        s_lev = box_levels[p_s].astype(np.int32)
        s_ext = float(root_extent) * (0.5 ** s_lev.astype(np.float64))
        diff_c = (box_centers[:, ne_tb[p_t]] - box_centers[:, p_s]).T
        v_raw = diff_c / s_ext[:, None] * 4.0
        v_int = np.rint(v_raw).astype(np.int64)
        if float(np.max(np.abs(v_raw - v_int))) > 1.0e-6:
            return None
        codes = (
            (v_int[:, 0] < 0).astype(np.int64)
            | ((v_int[:, 1] < 0).astype(np.int64) << 1)
            | ((v_int[:, 2] < 0).astype(np.int64) << 2)
        )
        tlevs = (
            np.clip(s_lev - table_starting_level, 0, orbit_data.n_tables - 1).astype(
                np.int32
            )
            if per_level_tables else np.zeros(p_s.size, np.int32)
        )
        scales = (
            np.ones(p_s.size) if scaling_power == 0
            else (s_ext / float(table_root_extent)) ** scaling_power
        )
        s_act = b2a[p_s].astype(np.int64)
        bi, si = int(orbit_data.encoding_base), int(orbit_data.encoding_shift)
        uk, inv = np.unique(
            np.column_stack([tlevs.astype(np.int64), np.abs(v_int)]),
            axis=0, return_inverse=True,
        )
        order = np.argsort(inv, kind="stable")
        sg = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(uk)))]
        pats, pkeys = [], []
        for gi, (tlev, ax, ay, az) in enumerate(uk.tolist()):
            idx_enc = ((ax + si) * bi + (ay + si)) * bi + (az + si)
            cid = int(orbit_data.case_indices[idx_enc])
            if cid < 0:
                return None
            p_gl = orbit_data.case_fwd_perm[cid][c2t]
            orb_id = int(orbit_data.case_to_orbit[cid])
            m_gl = np.ascontiguousarray(
                orbit_data.canonical_matrices[tlev, orb_id][
                    np.ix_(p_gl, p_gl)
                ].T,
                dtype=dt,
            )
            if (sgn := float(orbit_data.case_sign[cid])) != 1.0:
                m_gl = m_gl * sgn
            if symmetrize:
                m_gl = symmetrize_list1_block_3d(m_gl, q, (ax, ay, az))
            sl = order[sg[gi] : sg[gi + 1]]
            pats.append(FoldPattern(
                shell.modal_fold(m_gl).astype(dt, copy=False),
                p_t[sl].astype(np.int64), s_act[sl], codes[sl], scales[sl],
            ))
            pkeys.append((tlev, ax, ay, az))
        plan = List1FoldPlan(
            pats,
            shell.cheb_par,
            shell.rows.parity,
            n_sbox=n_act,
            n_tbox=n_tb,
            dtype=dt,
        )
        return cls(
            quad_order=q, plan=plan, pattern_keys=tuple(pkeys),
            box_gather_idx=b_gi, target_gather_idx=t_gi,
        )

    def apply_boxes(self, f_boxes: np.ndarray) -> np.ndarray:
        """Apply folded List 1 to ``(n_sbox, q^3)`` nodal densities."""
        f_arr = np.asarray(f_boxes)
        if f_arr.shape != (self.n_sbox, self.n_q):
            raise ValueError(
                f"expected f_boxes {(self.n_sbox, self.n_q)}, got {f_arr.shape}"
            )
        if np.iscomplexobj(f_arr) and self.plan.dtype.kind != "c":
            return self.apply_boxes(f_arr.real) + 1j * self.apply_boxes(f_arr.imag)
        if self.n_tbox == 0:
            return np.zeros((0, self.n_q), dtype=self.plan.dtype)
        x_2d = np.ascontiguousarray(
            _apply_separable_3d(
                np.ascontiguousarray(f_arr, self.plan.dtype),
                self.shell.c_gl_to_cheb_1d,
            ),
            dtype=self.plan.dtype,
        )
        with self.plan._lock:
            u_p = _get_c_runner(self.plan).run_to_panel_u(
                x_2d.view(self.plan.real_dtype)
            )
            return self._bf.run(u_p)

    def apply_particles(
        self, mode_coefs: np.ndarray, out_pot: np.ndarray | None = None,
        *, accumulate: bool = False,
    ) -> np.ndarray:
        """Apply folded List 1 on particle arrays using cached gather/scatter."""
        if self.box_gather_idx is None or self.target_gather_idx is None:
            raise RuntimeError("apply_particles requires from_orbit_data build")
        from volumential.tables.list1._blas_host import _get_host_kernel

        coef = np.asarray(mode_coefs)
        odt = (
            np.result_type(coef.dtype, self.dtype)
            if out_pot is None
            else np.dtype(out_pot.dtype)
        )
        res = np.zeros(coef.shape, dtype=odt) if out_pot is None else out_pot
        if self.n_tbox == 0:
            return res
        has_c = native_c_available()
        if (
            has_c
            and self.box_gather_idx.dtype == np.int32
            and self.dtype.kind == "f"
            and coef.dtype == self.dtype and coef.flags.c_contiguous
        ):
            f_box = np.empty((self.n_sbox, self.n_q), dtype=self.dtype)
            _get_host_kernel("gather", self.dtype.str)(
                n_q=self.n_q, mode_coefs=coef,
                box_gather_idx=self.box_gather_idx, f_box=f_box,
            )
        else:
            f_box = np.ascontiguousarray(coef[self.box_gather_idx])
        ub = self.apply_boxes(f_box)
        uo = (
            ub if ub.dtype == odt else np.ascontiguousarray(
                ub.real if (odt.kind == "f" and ub.dtype.kind == "c") else ub, odt
            )
        )
        if (
            has_c and odt.kind == "f" and res.flags.c_contiguous
            and self.target_gather_idx.dtype == np.int32
        ):
            _get_host_kernel("scatter", odt.str, accumulate=bool(accumulate))(
                n_q=self.n_q, u_box=uo,
                target_gather_idx=self.target_gather_idx, out_pot=res,
            )
        elif accumulate:
            res[self.target_gather_idx] += uo
        else:
            res[self.target_gather_idx] = uo
        return res


__all__ = [
    "GradedDenseFold",
    "modal_fold_list1_block_3d",
    "modal_fold_list1_blocks_3d",
    "modal_fold_parities_3d",
    "symmetrize_list1_block_3d",
]
