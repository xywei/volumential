# SPDX-License-Identifier: MIT
"""Exact folded List 1 apply for plain dense tables on 3D uniform and graded trees.

Supports all 139 3D 2:1 balanced interaction cases (1 self, 26 same-size,
56 fine-target/coarse-source, and 56 coarse-target/fine-source) with zero
PDE-basis projection and zero low-rank SVD truncation, delivering machine
precision (~1e-15) while sharing mirror-symmetric matrix products via
:class:`~volumential.fmm.list1_fold.List1FoldPlan` and fused OpenMP octant
butterfly reconstruction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from itertools import permutations, product
from typing import Any

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._array_memory import retained_bytes
from volumential.fmm._list1_fold_exec import NativeCRunner
from volumential.fmm._list1_fold_kernels import native_c_fold_kernel
from volumential.fmm._list1_grid_fold import _OctantRows, _run_walsh_butterfly
from volumential.fmm.list1_factored_table._symmetry import _apply_separable_3d
from volumential.fmm.list1_factored_table._types import _unit_box_gl_grid_3d
from volumential.fmm.list1_fold import FoldPattern, List1FoldPlan


@lru_cache(maxsize=64)
def _stabilizer_node_perms_3d(
    q_order: int, qtr_vec: tuple[int, int, int]
) -> tuple[np.ndarray, ...]:
    """Return all node permutations in :math:`B_3` stabilizing *qtr_vec*."""
    q = int(q_order)
    n_q = q**3
    idx = np.stack(
        np.unravel_index(np.arange(n_q, dtype=np.int64), (q, q, q)), axis=1
    )
    v = (int(qtr_vec[0]), int(qtr_vec[1]), int(qtr_vec[2]))
    perms: list[np.ndarray] = []
    for pm in permutations(range(3)):
        for sg in product((1, -1), repeat=3):
            if tuple(sg[k] * v[pm[k]] for k in range(3)) != v:
                continue
            p_idx = np.where(np.asarray(sg) < 0, q - 1 - idx[:, pm], idx[:, pm])
            flat = (p_idx[:, 0] * q + p_idx[:, 1]) * q + p_idx[:, 2]
            perms.append(np.ascontiguousarray(flat, dtype=np.int64))
    return tuple(perms)


def symmetrize_list1_block_3d(
    mat: np.ndarray,
    quad_order: int,
    qtr_vec: tuple[int, int, int],
) -> np.ndarray:
    """Average a ``(q^3, q^3)`` 3D List 1 block over its :math:`B_3` stabilizer.

    Cancels asymmetric numerical quadrature rounding so that mirror-antisymmetric
    parity blocks vanish to machine precision and :class:`List1FoldPlan` achieves
    full mirror-symmetry multiplication savings.
    """
    q = int(quad_order)
    v = (int(qtr_vec[0]), int(qtr_vec[1]), int(qtr_vec[2]))
    if v == (0, 0, 0):
        # Factor B_3 = S_3 \ltimes (Z/2)^3 into 3 reflections + 6 permutations
        # (9 passes instead of 48, exact to machine precision).
        cur = np.asarray(mat).reshape(q, q, q, q, q, q)
        cur = 0.5 * (cur + cur[::-1, :, :, ::-1, :, :])
        cur = 0.5 * (cur + cur[:, ::-1, :, :, ::-1, :])
        cur = 0.5 * (cur + cur[:, :, ::-1, :, :, ::-1])
        acc = np.zeros_like(cur)
        for p0, p1, p2 in permutations(range(3)):
            acc += cur.transpose(p0, p1, p2, p0 + 3, p1 + 3, p2 + 3)
        acc *= 1.0 / 6.0
        return np.ascontiguousarray(acc.reshape(q**3, q**3))
    perms = _stabilizer_node_perms_3d(q, v)
    if len(perms) <= 1:
        return np.ascontiguousarray(mat)
    acc_2d = np.zeros_like(mat)
    for perm in perms:
        acc_2d += mat[np.ix_(perm, perm)]
    acc_2d *= 1.0 / float(len(perms))
    return np.ascontiguousarray(acc_2d)


class _GlChebShell:
    """Kernel-independent 3D Gauss--Legendre <-> Chebyshev + octant basis data."""

    def __init__(self, quad_order: int) -> None:
        from volumential.fmm.pde_conforming.basis import (
            _mode_parity,
            _octant_host_tables,
            select_chebyshev_mode_indices,
        )

        self.quad_order = int(quad_order)
        self.n_q = self.quad_order**3
        _, self.pts_01, _, self.v_cheb_1d, self.c_gl_to_cheb_1d = (
            _unit_box_gl_grid_3d(self.quad_order)
        )
        self.v_cheb_1d_t = np.ascontiguousarray(self.v_cheb_1d.T, dtype=np.float64)
        self.c_gl_to_cheb_1d = np.ascontiguousarray(
            self.c_gl_to_cheb_1d, dtype=np.float64
        )
        self.rows = _OctantRows(self.quad_order)
        _, oct_node_idx, oct_par_signs = _octant_host_tables(3, self.quad_order)
        self.oct_node_idx = np.ascontiguousarray(oct_node_idx, dtype=np.int32)
        self.oct_par_signs = np.ascontiguousarray(oct_par_signs, dtype=np.float64)
        all_modes = select_chebyshev_mode_indices(3, self.quad_order, "max")
        self.cheb_par = np.asarray(
            [_mode_parity(m) for m in all_modes], dtype=np.int64
        )

    def modal_fold(self, mat_target_src: np.ndarray) -> np.ndarray:
        """Transform ``(target, source)`` nodal block to ``(cheb_mode, oct_row)``."""
        m_cheb = _apply_separable_3d(mat_target_src, self.v_cheb_1d_t)
        return self.rows.fold(m_cheb.T)


@lru_cache(maxsize=16)
def _gl_cheb_shell(quad_order: int) -> _GlChebShell:
    """Return cached :class:`_GlChebShell` for *quad_order*."""
    return _GlChebShell(int(quad_order))


def _canonical_gl_node_map(table0: Any, q_order: int) -> np.ndarray:
    """Return permutation ``c_to_tbl`` mapping canonical GL nodes to *table0*."""
    shell = _gl_cheb_shell(q_order)
    h = float(table0.source_box_extent)
    pts_tbl = np.asarray(table0.q_points, dtype=np.float64) / h
    dists = np.linalg.norm(shell.pts_01[:, None, :] - pts_tbl[None, :, :], axis=2)
    c_to_tbl = np.argmin(dists, axis=1).astype(np.int64)
    if float(np.max(dists[np.arange(shell.n_q), c_to_tbl])) > 1.0e-12:
        raise ValueError(
            "NearFieldInteractionTable nodes do not match canonical 3D "
            "Gauss--Legendre grid"
        )
    return c_to_tbl


class GradedDenseFold:
    """Exact folded List 1 evaluator for plain dense 3D tables on any 2:1 tree.

    Combines fast separable 3D Chebyshev source encoding, panel-parallel
    :class:`~volumential.fmm.list1_fold.List1FoldPlan` execution over all
    mirror-symmetry groups (same-size, coarse-to-fine, and fine-to-coarse),
    and fused OpenMP octant-butterfly reconstruction.

    Exposes :attr:`plan` directly so parameter-linear reuse
    (:meth:`List1FoldPlan.combine_packed_tables`) works out of the box.
    """

    def __init__(
        self,
        *,
        quad_order: int,
        plan: List1FoldPlan,
        pattern_keys: tuple[Any, ...],
        box_gather_idx: np.ndarray | None = None,
        target_gather_idx: np.ndarray | None = None,
    ) -> None:
        self.quad_order = int(quad_order)
        self.n_q = self.quad_order**3
        self.shell = _gl_cheb_shell(self.quad_order)
        self.plan = plan
        self.pattern_keys = tuple(pattern_keys)
        self.n_sbox = plan.n_sbox
        self.n_tbox = plan.n_tbox
        self.dtype = plan.dtype
        self.box_gather_idx = box_gather_idx
        self.target_gather_idx = target_gather_idx
        (
            self._oct_pan,
            self._oct_lane_re,
            self._oct_keep,
            self._oct_dst,
            self._oct_lane_im,
        ) = self.shell.rows.build_walsh_butterfly_tables(self.plan)
        self._bound_butterfly: Any = None
        self._bound_out: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Drop bound compiled butterfly state before pickling."""
        return {**self.__dict__, "_bound_butterfly": None, "_bound_out": None}

    @property
    def nbytes(self) -> int:
        """Host bytes retained by the plan and index arrays."""
        return retained_bytes(self)

    @classmethod
    def from_case_matrices(
        cls,
        quad_order: int,
        groups: Sequence[tuple[Any, ...]],
        mats: Mapping[Any, np.ndarray],
        *,
        n_sbox: int,
        n_tbox: int | None = None,
        dtype: Any = np.float64,
        symmetrize: bool = False,
        zero_block_tol: float | None = None,
    ) -> GradedDenseFold:
        """Build from ``(key, tbox, sbox, code[, scale])`` groups and dense blocks.

        :arg quad_order: 1D Gauss--Legendre order ``q >= 2``.
        :arg groups: sequence of ``(key, tbox, sbox, code)`` or
            ``(key, tbox, sbox, code, scale)`` tuples.
        :arg mats: mapping ``key -> (q^3, q^3)`` dense ``(target, source)``
            interaction matrix on the positive-quadrant representative.
        :arg n_sbox: number of source boxes.
        :arg n_tbox: number of target boxes (defaults to *n_sbox*).
        :arg dtype: working dtype (``float64``, ``float32``, ``complex128``,
            ``complex64``).
        :arg symmetrize: when ``True`` and *key* ends in a 3-tuple quarter-vector,
            symmetrize each block over its :math:`B_3` stabilizer before folding.
        """
        q = int(quad_order)
        shell = _gl_cheb_shell(q)
        dt = np.dtype(dtype)
        ntb = int(n_sbox if n_tbox is None else n_tbox)
        modal_cache: dict[Any, np.ndarray] = {}
        patterns: list[FoldPattern] = []
        keys: list[Any] = []
        for grp in groups:
            if len(grp) == 4:
                key, tbox, sbox, code = grp
                scale = np.ones(len(tbox), dtype=np.float64)
            elif len(grp) == 5:
                key, tbox, sbox, code, scale = grp
            else:
                raise ValueError(
                    "each group must be (key, tbox, sbox, code) or "
                    f"(key, tbox, sbox, code, scale), got length {len(grp)}"
                )
            if key not in modal_cache:
                mat = np.ascontiguousarray(mats[key], dtype=dt)
                if symmetrize and isinstance(key, tuple) and len(key) >= 3:
                    qvec = (int(key[-3]), int(key[-2]), int(key[-1]))
                    mat = symmetrize_list1_block_3d(mat, q, qvec)
                modal_cache[key] = shell.modal_fold(mat).astype(dt, copy=False)
            patterns.append(
                FoldPattern(
                    matrix=modal_cache[key],
                    tbox=np.asarray(tbox, dtype=np.int64),
                    sbox=np.asarray(sbox, dtype=np.int64),
                    code=np.asarray(code, dtype=np.int64),
                    scale=np.asarray(scale, dtype=np.float64),
                )
            )
            keys.append(key)
        plan = List1FoldPlan(
            patterns,
            shell.cheb_par,
            shell.rows.parity,
            n_sbox=int(n_sbox),
            n_tbox=ntb,
            dtype=dt,
            zero_block_tol=zero_block_tol,
        )
        return cls(quad_order=q, plan=plan, pattern_keys=tuple(keys))

    @classmethod
    def from_orbit_data(
        cls,
        *,
        table0: Any,
        orbit_data: Any,
        box_centers: np.ndarray,
        box_levels: np.ndarray,
        box_target_starts: np.ndarray,
        box_target_counts: np.ndarray,
        particle_local_ids: np.ndarray,
        target_boxes: np.ndarray,
        neighbor_source_boxes_starts: np.ndarray,
        neighbor_source_boxes_lists: np.ndarray,
        root_extent: float,
        table_root_extent: float,
        table_starting_level: int,
        case_encoding_bias: float,
        scaling_power: int,
        per_level_tables: bool,
        dtype: Any | None = None,
        symmetrize: bool = True,
    ) -> GradedDenseFold | None:
        """Build a :class:`GradedDenseFold` from traversal arrays and orbit data.

        Returns ``None`` if any active box is partially populated or the tree
        is not 3D Gauss--Legendre.
        """
        if int(orbit_data.dim) != 3:
            return None
        # Mirror folding assumes unsigned reflection symmetry (scalar kernels).
        # Signed/derivative kernels (e.g. Laplace-Dx) fall back to host BLAS.
        if np.any(orbit_data.case_sign != 1):
            return None
        q = int(table0.quad_order)
        n_q = int(orbit_data.n_q_points)
        if q**3 != n_q:
            return None
        c_to_tbl = _canonical_gl_node_map(table0, q)
        shell = _gl_cheb_shell(q)
        dt = np.dtype(
            orbit_data.canonical_matrices.dtype if dtype is None else dtype
        )

        target_boxes_i32 = np.asarray(target_boxes, dtype=np.int32)
        starts_i64 = np.asarray(neighbor_source_boxes_starts, dtype=np.int64)
        lists_i32 = np.asarray(neighbor_source_boxes_lists, dtype=np.int32)
        counts_i32 = np.asarray(box_target_counts, dtype=np.int32)
        starts_pt_i64 = np.asarray(box_target_starts, dtype=np.int64)
        lids_i32 = np.asarray(particle_local_ids, dtype=np.int32)

        if target_boxes_i32.size == 0:
            empty_plan = List1FoldPlan(
                [], shell.cheb_par, shell.rows.parity, n_sbox=0, n_tbox=0, dtype=dt
            )
            empty_idx = np.zeros((0, n_q), dtype=np.int32)
            return cls(
                quad_order=q,
                plan=empty_plan,
                pattern_keys=(),
                box_gather_idx=empty_idx,
                target_gather_idx=empty_idx,
            )

        tbox_counts = counts_i32[target_boxes_i32]
        if np.any((tbox_counts != 0) & (tbox_counts != n_q)):
            return None
        nonempty_tmask = tbox_counts == n_q
        nonempty_tboxes = target_boxes_i32[nonempty_tmask]
        n_tboxes = int(nonempty_tboxes.size)
        if n_tboxes == 0:
            empty_plan = List1FoldPlan(
                [], shell.cheb_par, shell.rows.parity, n_sbox=0, n_tbox=0, dtype=dt
            )
            empty_idx = np.zeros((0, n_q), dtype=np.int32)
            return cls(
                quad_order=q,
                plan=empty_plan,
                pattern_keys=(),
                box_gather_idx=empty_idx,
                target_gather_idx=empty_idx,
            )

        row_lens = np.diff(starts_i64)
        if np.all(nonempty_tmask):
            pair_tgt_pos = np.repeat(np.arange(n_tboxes, dtype=np.int32), row_lens)
            pair_sbox = lists_i32
        else:
            kept_rows = np.flatnonzero(nonempty_tmask)
            t_parts, s_parts = [], []
            for tgt_pos, idx in enumerate(kept_rows):
                a, b = int(starts_i64[idx]), int(starts_i64[idx + 1])
                if b > a:
                    t_parts.append(np.full(b - a, tgt_pos, dtype=np.int32))
                    s_parts.append(lists_i32[a:b])
            pair_tgt_pos = (
                np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.int32)
            )
            pair_sbox = (
                np.concatenate(s_parts) if s_parts else np.empty(0, dtype=np.int32)
            )

        if pair_sbox.size:
            s_cnts = counts_i32[pair_sbox]
            if np.any((s_cnts != 0) & (s_cnts != n_q)):
                return None
            s_nonempty = s_cnts == n_q
            if not np.all(s_nonempty):
                pair_tgt_pos = pair_tgt_pos[s_nonempty]
                pair_sbox = pair_sbox[s_nonempty]

        active_boxes = (
            np.unique(np.concatenate([nonempty_tboxes, pair_sbox]))
            if pair_sbox.size
            else np.unique(nonempty_tboxes)
        )
        n_active = int(active_boxes.size)
        box_to_active = np.full(len(box_levels), -1, dtype=np.int32)
        box_to_active[active_boxes] = np.arange(n_active, dtype=np.int32)

        raw_idx = (
            starts_pt_i64[active_boxes, None]
            + np.arange(n_q, dtype=np.int64)[None, :]
        )
        box_lids = lids_i32[raw_idx]
        if np.array_equal(box_lids[0], np.arange(n_q, dtype=np.int32)) and np.all(
            box_lids == box_lids[0:1]
        ):
            gather_tbl = np.ascontiguousarray(raw_idx, dtype=np.int64)
        else:
            gather_tbl = np.empty((n_active, n_q), dtype=np.int64)
            gather_tbl[np.arange(n_active, dtype=np.int64)[:, None], box_lids] = (
                raw_idx
            )
        # Reorder particle gather indices directly into canonical GL node order!
        gather_gl = np.ascontiguousarray(gather_tbl[:, c_to_tbl])
        gidx_dt = (
            np.int64
            if (gather_gl.size and int(gather_gl.max()) >= 2**31)
            else np.int32
        )
        box_gather_idx = np.ascontiguousarray(gather_gl, dtype=gidx_dt)
        target_gather_idx = np.ascontiguousarray(
            gather_gl[box_to_active[nonempty_tboxes]], dtype=gidx_dt
        )

        if pair_sbox.size == 0:
            empty_plan = List1FoldPlan(
                [],
                shell.cheb_par,
                shell.rows.parity,
                n_sbox=n_active,
                n_tbox=n_tboxes,
                dtype=dt,
            )
            return cls(
                quad_order=q,
                plan=empty_plan,
                pattern_keys=(),
                box_gather_idx=box_gather_idx,
                target_gather_idx=target_gather_idx,
            )

        # Compute exact quarter-vectors v = round((c_t - c_s) / h_s * 4)
        pair_tbox = nonempty_tboxes[pair_tgt_pos]
        s_levs = box_levels[pair_sbox].astype(np.int32)
        s_ext = float(root_extent) * (0.5 ** s_levs.astype(np.float64))
        v_raw = (
            (box_centers[:, pair_tbox] - box_centers[:, pair_sbox]).T
            / s_ext[:, None]
            * 4.0
        )
        v_int = np.rint(v_raw).astype(np.int64)
        if float(np.max(np.abs(v_raw - v_int))) > 1.0e-6:
            return None

        # Reflection code: bit a = 1 when v[a] < 0; positive-side vector |v|
        codes = (
            (v_int[:, 0] < 0).astype(np.int64)
            | ((v_int[:, 1] < 0).astype(np.int64) << 1)
            | ((v_int[:, 2] < 0).astype(np.int64) << 2)
        )
        v_abs = np.abs(v_int)
        if per_level_tables:
            pair_tlev = np.clip(
                s_levs - table_starting_level, 0, orbit_data.n_tables - 1
            ).astype(np.int32)
        else:
            pair_tlev = np.zeros(pair_sbox.size, dtype=np.int32)

        if scaling_power == 0:
            pair_scales = np.ones(pair_sbox.size, dtype=np.float64)
        else:
            pair_scales = (s_ext / float(table_root_extent)) ** scaling_power

        pair_s_act = box_to_active[pair_sbox].astype(np.int64)
        base_i = int(orbit_data.encoding_base)
        shift_i = int(orbit_data.encoding_shift)
        canon_mats = orbit_data.canonical_matrices  # (n_tables, n_orbits, s, t)

        # Group by (tlev, |vx|, |vy|, |vz|) -> one FoldPattern per group!
        keys_arr = np.column_stack([pair_tlev.astype(np.int64), v_abs])
        uniq_keys, inv_keys = np.unique(keys_arr, axis=0, return_inverse=True)
        order = np.argsort(inv_keys, kind="stable")
        counts_g = np.bincount(inv_keys, minlength=len(uniq_keys))
        starts_g = np.empty(len(uniq_keys) + 1, dtype=np.int64)
        starts_g[0] = 0
        np.cumsum(counts_g, out=starts_g[1:])

        patterns: list[FoldPattern] = []
        pattern_keys: list[tuple[int, int, int, int]] = []
        for g_idx, k_row in enumerate(uniq_keys.tolist()):
            tlev, ax, ay, az = (
                int(k_row[0]),
                int(k_row[1]),
                int(k_row[2]),
                int(k_row[3]),
            )
            enc = (
                ((ax + shift_i) * base_i + (ay + shift_i)) * base_i
                + (az + shift_i)
            )
            cid = int(orbit_data.case_indices[enc])
            if cid < 0:
                return None
            oid = int(orbit_data.case_to_orbit[cid])
            fwd_p = orbit_data.case_fwd_perm[cid]
            sgn = float(orbit_data.case_sign[cid])
            # T_tbl[t, s] = sgn * canon[tlev, oid, fwd_p[s], fwd_p[t]]
            c_mat = canon_mats[tlev, oid]
            # Reorder directly into canonical GL order:
            p_gl = fwd_p[c_to_tbl]
            mat_gl = np.ascontiguousarray(c_mat[np.ix_(p_gl, p_gl)].T, dtype=dt)
            if sgn != 1.0:
                mat_gl = mat_gl * sgn
            if symmetrize:
                mat_gl = symmetrize_list1_block_3d(mat_gl, q, (ax, ay, az))
            w_modal = shell.modal_fold(mat_gl).astype(dt, copy=False)
            sl = order[starts_g[g_idx] : starts_g[g_idx + 1]]
            patterns.append(
                FoldPattern(
                    matrix=w_modal,
                    tbox=pair_tgt_pos[sl].astype(np.int64),
                    sbox=pair_s_act[sl],
                    code=codes[sl],
                    scale=pair_scales[sl],
                )
            )
            pattern_keys.append((tlev, ax, ay, az))

        plan = List1FoldPlan(
            patterns,
            shell.cheb_par,
            shell.rows.parity,
            n_sbox=n_active,
            n_tbox=n_tboxes,
            dtype=dt,
        )
        return cls(
            quad_order=q,
            plan=plan,
            pattern_keys=tuple(pattern_keys),
            box_gather_idx=box_gather_idx,
            target_gather_idx=target_gather_idx,
        )

    def _get_runner(self) -> NativeCRunner:
        """Return or initialize the cached host C runner on :attr:`plan`."""
        with self.plan._lock:
            runner = self.plan._runners.get("c")
            if runner is None:
                runner = NativeCRunner(self.plan)
                self.plan._runners["c"] = runner
            return runner

    def apply_boxes(self, f_boxes: np.ndarray) -> np.ndarray:
        """Apply folded List 1 to ``(n_sbox, q^3)`` nodal densities."""
        f_arr = np.asarray(f_boxes)
        if f_arr.shape != (self.n_sbox, self.n_q):
            raise ValueError(
                f"expected f_boxes shape {(self.n_sbox, self.n_q)}, "
                f"got {f_arr.shape}"
            )
        if np.iscomplexobj(f_arr) and self.plan.dtype.kind != "c":
            return self.apply_boxes(f_arr.real) + 1j * self.apply_boxes(f_arr.imag)
        if self.n_tbox == 0:
            return np.zeros((0, self.n_q), dtype=self.plan.dtype)
        cheb = _apply_separable_3d(
            np.ascontiguousarray(f_arr, dtype=self.plan.dtype),
            self.shell.c_gl_to_cheb_1d,
        )
        runner = self._get_runner()
        x_2d = np.ascontiguousarray(cheb, dtype=self.plan.dtype)
        with self.plan._lock:
            u_panel = runner.run_to_panel_u(x_2d.view(self.plan.real_dtype))
            if self.plan.parts == 1:
                n_qpad = int(self._oct_dst.size)
                if self._bound_butterfly is None:
                    self._bound_out = np.empty(
                        (self.n_tbox, n_qpad), dtype=self.plan.dtype
                    )
                    knl = native_c_fold_kernel(
                        "octant_butterfly_walsh",
                        self.plan.real_dtype.str,
                        6,
                        (("width", self.plan.width),),
                        parallel=(self.n_tbox * self.n_q >= 131_072),
                    )
                    self._bound_butterfly = knl.bind(
                        u=u_panel,
                        oct_pan=self._oct_pan,
                        oct_lane=self._oct_lane_re,
                        oct_keep=self._oct_keep,
                        oct_dst=self._oct_dst,
                        out=self._bound_out,
                    )
                if n_qpad == self.n_q:
                    fresh = np.empty((self.n_tbox, self.n_q), dtype=self.plan.dtype)
                    self._bound_butterfly(out=fresh)
                    return fresh
                self._bound_butterfly()
                assert self._bound_out is not None
                return np.array(
                    self._bound_out[:, : self.n_q], copy=True, order="C"
                )
            return _run_walsh_butterfly(
                self.plan,
                u_panel,
                None,
                self._oct_pan,
                self._oct_lane_re,
                self._oct_lane_im,
                self._oct_keep,
                self._oct_dst,
                self.n_q,
                self.n_tbox,
            )

    def apply_particles(
        self,
        mode_coefs: np.ndarray,
        out_pot: np.ndarray | None = None,
        *,
        accumulate: bool = False,
    ) -> np.ndarray:
        """Apply folded List 1 on particle arrays using cached gather/scatter."""
        if self.box_gather_idx is None or self.target_gather_idx is None:
            raise RuntimeError(
                "apply_particles requires box_gather_idx and target_gather_idx "
                "(build via GradedDenseFold.from_orbit_data)"
            )
        from volumential.tables.list1._blas_host import _get_host_kernel

        coef_arr = np.asarray(mode_coefs)
        out_dt = (
            np.result_type(coef_arr.dtype, self.dtype)
            if out_pot is None
            else np.dtype(out_pot.dtype)
        )
        res = (
            np.zeros(coef_arr.shape, dtype=out_dt) if out_pot is None else out_pot
        )
        if self.n_tbox == 0:
            return res
        use_c = (
            native_c_available()
            and self.dtype.kind == "f"
            and coef_arr.dtype == self.dtype
            and coef_arr.flags.c_contiguous
            and self.box_gather_idx.dtype == np.int32
        )
        if use_c:
            f_box = np.empty((self.n_sbox, self.n_q), dtype=self.dtype)
            _get_host_kernel("gather", self.dtype.str)(
                n_q=self.n_q,
                mode_coefs=coef_arr,
                box_gather_idx=self.box_gather_idx,
                f_box=f_box,
            )
        else:
            f_box = np.ascontiguousarray(coef_arr[self.box_gather_idx])
        u_box = self.apply_boxes(f_box)
        u_out = (
            u_box
            if u_box.dtype == out_dt
            else np.ascontiguousarray(
                u_box.real
                if (out_dt.kind == "f" and u_box.dtype.kind == "c")
                else u_box,
                dtype=out_dt,
            )
        )
        if (
            native_c_available()
            and out_dt.kind == "f"
            and res.flags.c_contiguous
            and self.target_gather_idx.dtype == np.int32
        ):
            _get_host_kernel("scatter", out_dt.str, accumulate=bool(accumulate))(
                n_q=self.n_q,
                u_box=u_out,
                target_gather_idx=self.target_gather_idx,
                out_pot=res,
            )
        elif accumulate:
            res[self.target_gather_idx] += u_out
        else:
            res[self.target_gather_idx] = u_out
        return res


__all__ = [
    "GradedDenseFold",
    "symmetrize_list1_block_3d",
]
