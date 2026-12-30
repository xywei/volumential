# SPDX-License-Identifier: MIT
"""Factored O(q^4) 3D List 1 table representation, application, and builders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.host import single_thread_blas
from volumential.fmm._array_memory import retained_bytes
from volumential.fmm.list1_factored_table._serialization import (
    _pack_projected_payload,
    _unpack_projected_payload,
)
from volumential.fmm.list1_factored_table._symmetry import (
    _apply_separable_3d,
    _build_parity_blocked_self_core,
    _compress_orbit_svd,
    _decode_orbit_b_code,
    _eval_3d_pde_conforming_basis,
    _orbit_row_representatives_3d,
    _WeylCompressedSelf,
    build_canonical_dense_list1_tables,
)
from volumential.fmm.list1_factored_table._types import (
    ALL_NONSELF_OFFSETS_3D,
    CANONICAL_NONSELF_OFFSETS_3D,
    CANONICAL_ORBIT_NAMES_3D,
    FactoringMode,
    KernelKind,
    List1FactoredConfig,
    MemoryReport,
    _CanonicalOrbitFactor,
    _default_harm_deg_3d,
    _parallel_matmul,
    _solid_harmonic_axis_parities_3d,
    _unit_box_gl_grid_3d,
    _validate_kernel_and_param,
)
from volumential.fmm.list1_fold import List1Fold, folds_uniform_grid
from volumential.tables.orbits import b_code_node_permutation, reduced_entry_map


if TYPE_CHECKING:
    from volumential.fmm.pde_conforming.basis import BDEquivariantTargetBasis


class List1FactoredTable:
    """Factored :math:`O(q^4)` 3D List 1 boxcode interaction table.

    Stores **3** canonical non-self :math:`B_3` neighbor orbit factors (face,
    edge, vertex) and **1** :math:`B_3`-symmetric self-interaction operator,
    together with shared box-level muted-mode removal and PDE-conforming
    projection/lifting operators.

    Construct via :func:`build_list1_factored_table`,
    :meth:`from_canonical_tables`, or :func:`factor_near_field_table`.
    """

    def __init__(
        self,
        *,
        config: List1FactoredConfig,
        dtype: np.dtype[Any],
        v_cheb_1d: np.ndarray,
        c_gl_to_cheb_1d: np.ndarray,
        p_act: np.ndarray,
        r_act: np.ndarray,
        p_mut: np.ndarray,
        act_col_indices: np.ndarray,
        src_par: np.ndarray,
        src_perm_gather: np.ndarray,
        orbit_factors: tuple[Any, Any, Any],
        bd_target: BDEquivariantTargetBasis | None,
        u_oct_by_par: tuple[np.ndarray, ...] | None,
        oct_node_idx: np.ndarray,
        oct_par_signs: np.ndarray,
        s_raw_self: np.ndarray | None,
        self_residual_core: Any | None,
        self_weyl: Any | None,
    ) -> None:
        self.config = config
        self.dtype = np.dtype(dtype)
        self.quad_order = int(config.quad_order)
        self.n_q = self.quad_order**3
        self.v_cheb_1d = v_cheb_1d
        self.c_gl_to_cheb_1d = c_gl_to_cheb_1d
        self.act_col_indices = act_col_indices
        self.n_src_active = int(r_act.shape[1])
        self.n_muted_removed = int(p_mut.shape[0])
        self.src_par = src_par
        self.src_perm_gather = src_perm_gather
        self.orbit_factors = orbit_factors
        self._u_oct_by_par = u_oct_by_par
        self._oct_node_idx = oct_node_idx
        self._oct_par_signs = oct_par_signs
        self._self_residual_core = self_residual_core
        self._self_weyl = self_weyl
        self._grid_folds: dict[Any, Any] = {}

        self.n_tgt_modes = (
            int(bd_target.n_orth) if bd_target is not None else self.n_q
        )
        self.tgt_par = (
            np.asarray(bd_target.q_par, dtype=np.int32)
            if bd_target is not None
            else np.zeros(0, dtype=np.int32)
        )

        # The dense operators that this constructor gets are not kept. Their
        # parity blocks below hold the same numbers, and the methods that need a
        # dense form (reconstruct_*, u_pde, p_pde) rebuild it from them.

        # Precompute sparse parity-blocked muted-column mixing for fast O(q^4) encode
        from volumential.fmm.pde_conforming.basis import (
            _mode_parity,
            _octant_host_tables,
            select_chebyshev_mode_indices,
        )

        all_modes = select_chebyshev_mode_indices(3, self.quad_order, "max")
        cheb_par = np.asarray([_mode_parity(m) for m in all_modes], dtype=np.int32)
        self._cheb_par_indices = tuple(
            np.flatnonzero(cheb_par == p).astype(np.int32) for p in range(8)
        )
        act_mask = np.zeros(self.n_q, dtype=bool)
        act_mask[act_col_indices] = True
        mut_cols = np.flatnonzero(~act_mask).astype(np.int32)
        self._mut_col_indices = mut_cols
        self._p_act_mut_blocks: tuple[
            tuple[np.ndarray, np.ndarray, np.ndarray], ...
        ] = tuple(
            (
                np.flatnonzero(self.src_par == p).astype(np.int32),
                mut_cols[cheb_par[mut_cols] == p],
                np.ascontiguousarray(
                    p_act[
                        np.ix_(
                            np.flatnonzero(self.src_par == p),
                            mut_cols[cheb_par[mut_cols] == p],
                        )
                    ]
                ),
            )
            for p in range(8)
        )

        # Precompute octant-folded parity blocks of s_raw_self (64x smaller!)
        oct_flat, _, _ = _octant_host_tables(3, self.quad_order)
        if s_raw_self is not None:
            s_oct = s_raw_self[oct_flat, :]
            self._s_raw_oct_by_par: tuple[np.ndarray, ...] | None = tuple(
                np.ascontiguousarray(s_oct[:, self._cheb_par_indices[p]])
                for p in range(8)
            )
        else:
            self._s_raw_oct_by_par = None

        # Precompute B_3 reflection sign tables for all 8 reflection masks
        masks = np.arange(8, dtype=np.int32)[:, None]
        src_bits = masks & self.src_par[None, :]
        src_pop = (src_bits & 1) + ((src_bits >> 1) & 1) + ((src_bits >> 2) & 1)
        self._src_refl_signs = np.ascontiguousarray(
            np.where((src_pop & 1) == 0, 1.0, -1.0), dtype=np.float64
        )
        if bd_target is not None:
            tgt_bits = masks & self.tgt_par[None, :]
            tgt_pop = (tgt_bits & 1) + ((tgt_bits >> 1) & 1) + ((tgt_bits >> 2) & 1)
            self._tgt_refl_signs = np.ascontiguousarray(
                np.where((tgt_pop & 1) == 0, 1.0, -1.0), dtype=np.float64
            )
            # Precompute per-parity indices for octant-folded decode
            self._tgt_par_indices = tuple(
                np.flatnonzero(self.tgt_par == p).astype(np.int32) for p in range(8)
            )
            # Precompute parity-blocked S_3 permutation actions A_pi (8x smaller!)
            perm_blocks: list[
                tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] | None
            ] = []
            for p_idx, a_perm in enumerate(bd_target.A_Q_by_perm):
                if a_perm is None:
                    perm_blocks.append(None)
                    continue
                mat = np.asarray(a_perm, dtype=self.dtype)
                pi = bd_target.perm_list[p_idx]
                blocks_pi: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                for p_in in range(8):
                    cols_in = self._tgt_par_indices[p_in]
                    if cols_in.size == 0:
                        continue
                    # Output parity p_out has bit a = bit pi[a] of p_in
                    p_out = 0
                    for a, src_a in enumerate(pi):
                        if (p_in >> src_a) & 1:
                            p_out |= 1 << a
                    rows_out = self._tgt_par_indices[p_out]
                    blocks_pi.append(
                        (
                            rows_out,
                            cols_in,
                            np.ascontiguousarray(mat[np.ix_(rows_out, cols_in)].T),
                        )
                    )
                perm_blocks.append(tuple(blocks_pi))
            self._a_perm_blocks = tuple(perm_blocks)
        else:
            self._tgt_refl_signs = np.zeros((8, 0), dtype=np.float64)
            self._tgt_par_indices = ()
            self._a_perm_blocks = ()

        # Precompute B_3 lookup for all 26 non-self offsets grouped by orbit
        self._offset_meta: dict[
            tuple[int, int, int], tuple[int, int, tuple[int, int, int], int, int]
        ] = {d: _decode_orbit_b_code(d) for d in ALL_NONSELF_OFFSETS_3D}
        self._offsets_by_orbit: tuple[tuple[tuple[int, int, int], ...], ...] = tuple(
            tuple(
                d for d in ALL_NONSELF_OFFSETS_3D if self._offset_meta[d][0] == oid
            )
            for oid in range(3)
        )

        # Precompute node permutations for exact_orbit mode
        self._offset_node_perm: dict[tuple[int, int, int], np.ndarray] = {}
        if config.factoring_mode == "exact_orbit":
            for d, (_, b_code, _, _, _) in self._offset_meta.items():
                self._offset_node_perm[d] = b_code_node_permutation(
                    b_code, self.quad_order, 3
                )

    @classmethod
    def from_canonical_tables(
        cls,
        config: List1FactoredConfig,
        t_self: np.ndarray,
        canonical_neighbors: Mapping[tuple[int, int, int], np.ndarray],
    ) -> List1FactoredTable:
        """Factor pre-built canonical 3D List 1 blocks into a factored table.

        :arg config: Factoring configuration.
        :arg t_self: Dense ``(q^3, q^3)`` self-interaction matrix.
        :arg canonical_neighbors: Mapping from the 3 canonical offsets in
            :data:`CANONICAL_NONSELF_OFFSETS_3D` to their ``(q^3, q^3)`` matrices.
        """
        q = int(config.quad_order)
        n_q = q**3
        kind, p_val, sigma, dtype = _validate_kernel_and_param(
            config.kernel, config.param
        )
        h = float(config.box_extent)
        sigma_hat = sigma * (h * h)

        t_self_arr = np.ascontiguousarray(t_self, dtype=dtype)
        if t_self_arr.shape != (n_q, n_q):
            raise ValueError(
                f"t_self must have shape {(n_q, n_q)}, got {t_self_arr.shape}"
            )
        canon_mats: list[np.ndarray] = []
        for d in CANONICAL_NONSELF_OFFSETS_3D:
            if d not in canonical_neighbors:
                raise KeyError(
                    f"canonical_neighbors missing required canonical offset {d!r}"
                )
            arr = np.ascontiguousarray(canonical_neighbors[d], dtype=dtype)
            if arr.shape != (n_q, n_q):
                raise ValueError(
                    f"canonical_neighbors[{d!r}] must have shape "
                    f"{(n_q, n_q)}, got {arr.shape}"
                )
            canon_mats.append(arr)

        from volumential.fmm.pde_conforming.basis import (
            _build_particular_solver_derivatives,
            _octant_host_tables,
            _strip_muted_bubbles_basis,
            _whole_density_particular_operator,
            build_bd_equivariant_target_basis,
            build_bd_source_mode_maps,
            select_chebyshev_mode_indices,
        )

        pts_c, _, w3, v_1d, c_1d = _unit_box_gl_grid_3d(q)
        modes_src = select_chebyshev_mode_indices(3, q, "max")

        if config.strip_muted:
            p_act, r_act, p_mut, u_mut_map = _strip_muted_bubbles_basis(
                3, modes_src, pts_c.T, sigma_hat=sigma_hat
            )
            u_mut_0 = u_mut_map[(0, 0, 0)]
        else:
            p_act = np.eye(n_q, dtype=np.float64)
            r_act = np.eye(n_q, dtype=np.float64)
            p_mut = np.zeros((0, n_q), dtype=np.float64)
            u_mut_0 = np.zeros((n_q, 0), dtype=np.float64)

        act_cols = np.asarray(
            [
                int(np.flatnonzero(np.abs(r_act[:, j]) > 1e-14)[0])
                for j in range(r_act.shape[1])
            ],
            dtype=np.int32,
        )
        modes_act = [modes_src[int(i)] for i in act_cols]
        src_par, src_perm_gather, is_sd_inv = build_bd_source_mode_maps(modes_act, 3)
        if not is_sd_inv:
            raise RuntimeError(
                "Active muted-stripped source modes lost S_3 invariance"
            )

        # Build V_src = V_3 @ R_act via separable 1D basis at selected active cols
        # Notice R_act selects columns act_cols of V_3!
        v_src = np.empty((n_q, act_cols.size), dtype=np.float64)
        idx_m = np.asarray(modes_act, dtype=np.int32)
        g0, g1, g2 = np.meshgrid(
            np.arange(q), np.arange(q), np.arange(q), indexing="ij"
        )
        i0, i1, i2 = g0.ravel(), g1.ravel(), g2.ravel()
        v_src = np.ascontiguousarray(
            v_1d[i0[:, None], idx_m[None, :, 0]]
            * v_1d[i1[:, None], idx_m[None, :, 1]]
            * v_1d[i2[:, None], idx_m[None, :, 2]],
            dtype=np.float64,
        )

        oct_flat, oct_node_idx, oct_par_signs = _octant_host_tables(3, q)

        if config.factoring_mode == "pde_conforming":
            harm_deg = (
                _default_harm_deg_3d(q)
                if config.harm_deg is None
                else int(config.harm_deg)
            )
            v_pde = _eval_3d_pde_conforming_basis(pts_c, harm_deg, kind, p_val, h)
            h_par = _solid_harmonic_axis_parities_3d(harm_deg)
            bd_target = build_bd_equivariant_target_basis(v_pde, w3, q, 3, h_par)
            if not bd_target.is_sd_equivariant:
                raise RuntimeError(
                    "PDE-conforming orthonormal target basis failed S_3 equivariance"
                )
            p_q = np.ascontiguousarray(bd_target.P_Q, dtype=dtype)
            q_h = np.ascontiguousarray(bd_target.Q_H, dtype=dtype)

            # Precompute octant-folded target decode blocks (8x smaller!)
            q_par_arr = np.asarray(bd_target.q_par, dtype=np.int32)
            q_oct_rows = q_h[oct_flat, :]
            u_oct_by_par = tuple(
                np.ascontiguousarray(q_oct_rows[:, np.flatnonzero(q_par_arr == p)])
                for p in range(8)
            )

            # Build the 3 canonical O(q^4) non-self core tables in parallel
            v_src_dt = np.ascontiguousarray(v_src, dtype=dtype)
            orbits_list: list[_CanonicalOrbitFactor] = []
            for oid, (cname, c_delta, t_mat) in enumerate(
                zip(
                    CANONICAL_ORBIT_NAMES_3D,
                    CANONICAL_NONSELF_OFFSETS_3D,
                    canon_mats,
                    strict=True,
                )
            ):
                pq_t = _parallel_matmul(p_q, t_mat)
                core_c = np.ascontiguousarray(
                    _parallel_matmul(pq_t, v_src_dt), dtype=dtype
                )
                is_svd, rank, c_dense, u_l, v_r = _compress_orbit_svd(
                    core_c,
                    tol=config.svd_tol,
                    rank_ratio=config.svd_rank_ratio,
                    force_svd=False,
                )
                orbits_list.append(
                    _CanonicalOrbitFactor(
                        orbit_id=oid,
                        name=cname,
                        canonical_offset=c_delta,
                        is_svd=is_svd,
                        rank=rank,
                        core=c_dense,
                        u_left=u_l,
                        v_right=v_r,
                    )
                )

            # Exact O_h-symmetric local particular solution S_up on [0, h]^3:
            # (-Delta_phys + sigma) u_p = f
            # <=> (-Delta_unit + h^2 sigma) (u_p / h^2) = f
            s_up_unit = _build_particular_solver_derivatives(
                3, modes_src, pts_c.T, sigma_hat=sigma_hat
            )[(0, 0, 0)]
            s_up_phys = (h * h) * s_up_unit
            s_act_phys = np.ascontiguousarray(s_up_phys @ r_act, dtype=dtype)
            # u_p is taken of the whole density, not of its active part alone:
            # the muted modes' projected self-residual is folded in here.
            s_raw_self = np.ascontiguousarray(
                _whole_density_particular_operator(
                    s_up_phys, r_act, p_act, (h * h) * u_mut_0, p_mut, q_h, p_q
                ),
                dtype=dtype,
            )

            # The self-residual (T_self V_3 - S_up) is homogeneous & B_3-invariant.
            # Only its active columns need a stored core:
            t_self_v = _parallel_matmul(t_self_arr, v_src_dt)
            t_self_v -= s_act_phys
            t_self_rem_core = np.ascontiguousarray(
                _parallel_matmul(p_q, t_self_v), dtype=dtype
            )
            self_res_core = _build_parity_blocked_self_core(
                t_self_rem_core, src_par, q_par_arr
            )

            return cls(
                config=config,
                dtype=dtype,
                v_cheb_1d=v_1d,
                c_gl_to_cheb_1d=c_1d,
                p_act=np.ascontiguousarray(p_act, dtype=np.float64),
                r_act=np.ascontiguousarray(r_act, dtype=np.float64),
                p_mut=np.ascontiguousarray(p_mut, dtype=np.float64),
                act_col_indices=act_cols,
                src_par=src_par,
                src_perm_gather=src_perm_gather,
                orbit_factors=(orbits_list[0], orbits_list[1], orbits_list[2]),
                bd_target=bd_target,
                u_oct_by_par=u_oct_by_par,
                oct_node_idx=oct_node_idx,
                oct_par_signs=oct_par_signs,
                s_raw_self=s_raw_self,
                self_residual_core=self_res_core,
                self_weyl=None,
            )

        # exact_orbit mode: exact muted-mode stripping + 3 canonical orbit SVDs
        # + 48-element B_3 Weyl-chamber self compression!
        v_src_dt_eo = np.ascontiguousarray(v_src, dtype=dtype)
        eff_tol = 1.0e-13 if config.svd_tol is None else float(config.svd_tol)
        orbits_list = []
        for oid, (cname, c_delta, t_mat) in enumerate(
            zip(
                CANONICAL_ORBIT_NAMES_3D,
                CANONICAL_NONSELF_OFFSETS_3D,
                canon_mats,
                strict=True,
            )
        ):
            # Exact source-muted matrix (q^3, M_src)
            a_c = np.ascontiguousarray(
                _parallel_matmul(t_mat, v_src_dt_eo), dtype=dtype
            )
            is_svd, rank, c_dense, u_l, v_r = _compress_orbit_svd(
                a_c,
                tol=eff_tol,
                rank_ratio=1.0,
                force_svd=True,
            )
            orbits_list.append(
                _CanonicalOrbitFactor(
                    orbit_id=oid,
                    name=cname,
                    canonical_offset=c_delta,
                    is_svd=is_svd,
                    rank=rank,
                    core=c_dense,
                    u_left=u_l,
                    v_right=v_r,
                )
            )

        rep_rows, row_to_rep, row_to_stab, stab_perms = (
            _orbit_row_representatives_3d(q, (0, 0, 0))
        )
        self_weyl = _WeylCompressedSelf(
            rep_rows=rep_rows,
            row_to_rep=row_to_rep,
            row_to_stab=row_to_stab,
            stab_perms=tuple(stab_perms),
            rep_mat=np.ascontiguousarray(t_self_arr[rep_rows, :], dtype=dtype),
        )
        return cls(
            config=config,
            dtype=dtype,
            v_cheb_1d=v_1d,
            c_gl_to_cheb_1d=c_1d,
            p_act=np.ascontiguousarray(p_act, dtype=np.float64),
            r_act=np.ascontiguousarray(r_act, dtype=np.float64),
            p_mut=np.ascontiguousarray(p_mut, dtype=np.float64),
            act_col_indices=act_cols,
            src_par=src_par,
            src_perm_gather=src_perm_gather,
            orbit_factors=(orbits_list[0], orbits_list[1], orbits_list[2]),
            bd_target=None,
            u_oct_by_par=None,
            oct_node_idx=oct_node_idx,
            oct_par_signs=oct_par_signs,
            s_raw_self=None,
            self_residual_core=None,
            self_weyl=self_weyl,
        )

    @property
    def u_pde(self) -> np.ndarray | None:
        """Shared :math:`L^2(w)`-orthonormal PDE target basis ``(q^3, M_tgt)``."""
        if self._u_oct_by_par is None:
            return None
        return self._unfold_octant_blocks(self._u_oct_by_par, self._tgt_par_indices)

    @property
    def p_pde(self) -> np.ndarray | None:
        """Shared :math:`L^2(w)`-orthogonal PDE projector ``(M_tgt, q^3)``."""
        u_pde = self.u_pde
        if u_pde is None:
            return None
        w3 = _unit_box_gl_grid_3d(self.quad_order)[2]
        return np.ascontiguousarray(u_pde.conj().T * w3[None, :])

    @property
    def p_act(self) -> np.ndarray:
        """Oblique projector ``(M_src, q^3)`` of Chebyshev on active modes."""
        out = np.zeros((self.n_src_active, self.n_q), dtype=np.float64)
        out[np.arange(self.n_src_active), self.act_col_indices] = 1.0
        for a_rows, m_cols, blk in self._p_act_mut_blocks:
            out[np.ix_(a_rows, m_cols)] = blk
        return out

    def _unfold_octant_blocks(
        self, blocks: Sequence[np.ndarray], columns: Sequence[np.ndarray]
    ) -> np.ndarray:
        """Return the dense nodal matrix of 8 parity blocks on the octant."""
        out = np.zeros((self.n_q, sum(c.size for c in columns)), dtype=self.dtype)
        for p, (blk, cols) in enumerate(zip(blocks, columns, strict=True)):
            signs = self._oct_par_signs[:, p : p + 1]
            out[:, cols] = signs * blk[self._oct_node_idx, :]
        return out

    def encode_source_boxes(
        self, f_boxes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode nodal source boxes ``(..., q^3)`` into ``(src_act, cheb_raw)``.

        Performs separable 3D Chebyshev projection in :math:`O(q^4)` FLOPs per box
        followed by sparse parity-blocked oblique muted-bubble removal
        yielding ``M_src = q^3 - max(0, q - 4)^3 = O(q^2)`` active modes per box.
        """
        f_arr = np.asarray(f_boxes)
        if f_arr.shape[-1] != self.n_q:
            raise ValueError(
                f"Expected trailing axis {self.n_q}, got shape {f_arr.shape}"
            )
        lead = f_arr.shape[:-1]
        cheb_raw = _apply_separable_3d(f_arr, self.c_gl_to_cheb_1d)
        if self.n_muted_removed == 0:
            return cheb_raw, cheb_raw
        c_flat = cheb_raw.reshape(-1, self.n_q)
        src_act = np.ascontiguousarray(c_flat[:, self.act_col_indices])
        for a_rows, m_cols, blk in self._p_act_mut_blocks:
            if a_rows.size and m_cols.size:
                src_act[:, a_rows] += _parallel_matmul(c_flat[:, m_cols], blk.T)
        return src_act.reshape(*lead, self.n_src_active), cheb_raw

    def decode_target_modes(
        self,
        u_modes: np.ndarray,
        *,
        cheb_self: np.ndarray | None = None,
    ) -> np.ndarray:
        """Lift accumulated PDE target modes ``(..., M_tgt)`` to ``(..., q^3)``.

        Uses 8-way parity-blocked positive-octant folding and butterfly
        reconstruction (8x fewer operations than dense lifting), and folds the
        local particular solution :math:`u_p` of the whole density (with the
        muted modes' projected self-residual) directly into the octant
        parity sectors when *cheb_self* is provided (64x fewer FLOPs than dense).
        """
        if self._u_oct_by_par is None:
            raise RuntimeError(
                "decode_target_modes requires factoring_mode='pde_conforming'"
            )
        lead = u_modes.shape[:-1]
        n_oct = int(self._u_oct_by_par[0].shape[0])
        out_dt = np.result_type(u_modes.dtype, self.dtype)
        u_flat = u_modes.reshape(-1, self.n_tgt_modes)
        n_boxes = u_flat.shape[0]
        c_flat = (
            cheb_self.reshape(n_boxes, self.n_q) if cheb_self is not None else None
        )
        # Butterfly accumulate directly over the 8 parity sectors
        out = np.zeros((n_boxes, self.n_q), dtype=out_dt)
        node_oct = self._oct_node_idx
        par_signs = self._oct_par_signs
        for p in range(8):
            cols_p = self._tgt_par_indices[p]
            oct_p = (
                u_flat[:, cols_p] @ self._u_oct_by_par[p].T
                if cols_p.size
                else np.zeros((n_boxes, n_oct), dtype=out_dt)
            )
            if c_flat is not None and self._s_raw_oct_by_par is not None:
                c_cols_p = self._cheb_par_indices[p]
                if c_cols_p.size:
                    oct_p = oct_p + c_flat[:, c_cols_p] @ self._s_raw_oct_by_par[p].T
            out += oct_p[:, node_oct] * par_signs[None, :, p]
        return np.ascontiguousarray(out.reshape(*lead, self.n_q), dtype=out_dt)

    def _transform_src_modes_for_b3(
        self, src_act: np.ndarray, perm_idx: int, refl_mask: int
    ) -> np.ndarray:
        """Apply :math:`B_3` element ``(perm_idx, refl_mask)`` to source modes."""
        x = src_act[..., self.src_perm_gather[perm_idx]]
        if refl_mask != 0:
            x = x * self._src_refl_signs[refl_mask]
        return x

    def _transform_tgt_modes_for_b3(
        self, tgt_modes: np.ndarray, perm_idx: int, refl_mask: int
    ) -> np.ndarray:
        """Apply :math:`B_3` target action ``A_pi @ D_r`` in parity blocks."""
        y = tgt_modes
        if refl_mask != 0:
            y = y * self._tgt_refl_signs[refl_mask]
        blocks_pi = self._a_perm_blocks[perm_idx]
        if blocks_pi is None:
            return y
        lead = y.shape[:-1]
        y_flat = y.reshape(-1, self.n_tgt_modes)
        out = np.empty_like(y_flat)
        for rows_out, cols_in, blk_t in blocks_pi:
            out[:, rows_out] = y_flat[:, cols_in] @ blk_t
        return out.reshape(*lead, self.n_tgt_modes)

    def apply_neighbor_modes(
        self, delta: tuple[int, int, int], src_act: np.ndarray
    ) -> np.ndarray:
        """Apply non-self List 1 neighbor *delta* to source modes ``(..., M_src)``.

        In ``"pde_conforming"`` mode returns target PDE modes ``(..., M_tgt)``;
        in ``"exact_orbit"`` mode returns nodal target values ``(..., q^3)``.
        """
        orbit_id, _, _, perm_idx, refl_mask = self._offset_meta[
            (int(delta[0]), int(delta[1]), int(delta[2]))
        ]
        orb = self.orbit_factors[orbit_id]
        src_t = self._transform_src_modes_for_b3(src_act, perm_idx, refl_mask)
        y_canon = orb.apply(src_t)
        if self.config.factoring_mode == "pde_conforming":
            return self._transform_tgt_modes_for_b3(y_canon, perm_idx, refl_mask)
        # exact_orbit: permute canonical target nodes to delta's orientation
        perm = self._offset_node_perm[(int(delta[0]), int(delta[1]), int(delta[2]))]
        return y_canon[..., perm]

    def reconstruct_neighbor_matrix(self, delta: tuple[int, int, int]) -> np.ndarray:
        """Reconstruct the ``(q^3, q^3)`` nodal interaction matrix for *delta*."""
        d = (int(delta[0]), int(delta[1]), int(delta[2]))
        orbit_id, b_code, _, perm_idx, refl_mask = self._offset_meta[d]
        orb = self.orbit_factors[orbit_id]
        core_c = orb.materialize_core()

        # Reconstruct nodal canonical matrix first or via modal B_3 transform!
        # Using modal B_3 transform directly tests the exact B_3 equivariant path:
        if self.config.factoring_mode == "pde_conforming":
            u_pde = self.u_pde
            assert u_pde is not None
            # Modal core for delta: (A_pi D_r) @ core_c @ S_g
            # Source S_g maps c_act -> c_act[gather[pi]] * signs[r]
            g_idx = self.src_perm_gather[perm_idx]
            s_sgn = self._src_refl_signs[refl_mask]
            # (core_c @ S_g)[:, j] = sum_m core_c[:, m] s_sgn[m] delta_{g_idx[m], j}
            inv_g = np.argsort(g_idx)
            core_d = core_c[:, inv_g] * s_sgn[None, inv_g]
            core_d = self._transform_tgt_modes_for_b3(
                core_d.T, perm_idx, refl_mask
            ).T
            # Lift to nodal: Q_H @ core_d @ P_act @ C_3
            t_cheb = np.ascontiguousarray(
                (u_pde @ core_d) @ self.p_act, dtype=self.dtype
            )
            # Apply C_3^T on the right via separable 3D contraction on rows!
            return _apply_separable_3d(t_cheb, self.c_gl_to_cheb_1d.T)

        # exact_orbit: core_c is (q^3, M_src) in canonical frame
        # T_delta = P_fwd @ (core_c @ S_g @ P_act @ C_3)
        perm = b_code_node_permutation(b_code, self.quad_order, 3)
        g_idx = self.src_perm_gather[perm_idx]
        s_sgn = self._src_refl_signs[refl_mask]
        inv_g = np.argsort(g_idx)
        a_d = core_c[perm, :][:, inv_g] * s_sgn[None, inv_g]
        t_cheb = np.ascontiguousarray(a_d @ self.p_act, dtype=self.dtype)
        return _apply_separable_3d(t_cheb, self.c_gl_to_cheb_1d.T)

    def reconstruct_self_matrix(self) -> np.ndarray:
        """Reconstruct the ``(q^3, q^3)`` self-interaction matrix."""
        if self.config.factoring_mode == "exact_orbit":
            assert self._self_weyl is not None
            return self._self_weyl.reconstruct_dense()
        u_pde = self.u_pde
        assert (
            u_pde is not None
            and self._self_residual_core is not None
            and self._s_raw_oct_by_par is not None
        )
        res_dense = self._self_residual_core.materialize_dense()
        s_raw = self._unfold_octant_blocks(
            self._s_raw_oct_by_par, self._cheb_par_indices
        )
        t_cheb = s_raw + (u_pde @ res_dense) @ self.p_act
        return _apply_separable_3d(
            np.ascontiguousarray(t_cheb, dtype=self.dtype), self.c_gl_to_cheb_1d.T
        )

    def apply_stencil_27(
        self,
        f_stencil: Mapping[tuple[int, int, int], np.ndarray] | np.ndarray,
    ) -> np.ndarray:
        """Evaluate the full 27-box List 1 potential on the center target box.

        :arg f_stencil: Either a mapping ``offset -> f_box (q^3,)`` where
            ``offset = target_box - source_box`` in ``{-1, 0, 1}^3``, or an
            array of shape ``(3, 3, 3, q^3)`` indexed by
            ``(dx + 1, dy + 1, dz + 1)`` for ``source_offset = (dx, dy, dz)``
            relative to the target box (so ``delta = (-dx, -dy, -dz)``).
        :returns: Target potential at the center box's ``q^3`` nodes.
        """
        if isinstance(f_stencil, Mapping):
            offsets = list(f_stencil.keys())
            f_stack = np.stack([np.asarray(f_stencil[o]) for o in offsets], axis=0)
            src_act_all, cheb_all = self.encode_source_boxes(f_stack)
            idx_map = {
                (int(o[0]), int(o[1]), int(o[2])): i for i, o in enumerate(offsets)
            }
            if self.config.factoring_mode == "pde_conforming":
                assert self._self_residual_core is not None
                out_dt = np.result_type(f_stack.dtype, self.dtype)
                acc = np.zeros(self.n_tgt_modes, dtype=out_dt)
                cheb_self: np.ndarray | None = None
                if (0, 0, 0) in idx_map:
                    i0 = idx_map[(0, 0, 0)]
                    cheb_self = cheb_all[i0]
                    acc = acc + self._self_residual_core.apply(src_act_all[i0])
                for d, idx in idx_map.items():
                    if d != (0, 0, 0):
                        acc = acc + self.apply_neighbor_modes(d, src_act_all[idx])
                return self.decode_target_modes(acc, cheb_self=cheb_self)

            assert self._self_weyl is not None
            out_dt = np.result_type(f_stack.dtype, self.dtype)
            out = np.zeros(self.n_q, dtype=out_dt)
            if (0, 0, 0) in idx_map:
                i0 = idx_map[(0, 0, 0)]
                out = out + self._self_weyl.apply(f_stack[i0 : i0 + 1])[0]
            for d, idx in idx_map.items():
                if d != (0, 0, 0):
                    out = out + self.apply_neighbor_modes(d, src_act_all[idx])
            return out

        arr = np.asarray(f_stencil)
        if arr.shape != (3, 3, 3, self.n_q):
            raise ValueError(
                f"Expected f_stencil shape (3, 3, 3, {self.n_q}), got {arr.shape}"
            )
        f_flat = arr.reshape(27, self.n_q)
        src_act_all, cheb_all = self.encode_source_boxes(f_flat)
        if self.config.factoring_mode == "pde_conforming":
            assert self._self_residual_core is not None
            out_dt = np.result_type(arr.dtype, self.dtype)
            acc = self._self_residual_core.apply(src_act_all[13]).astype(
                out_dt, copy=True
            )
            for idx, (sx, sy, sz) in enumerate(
                (ix, iy, iz)
                for ix in (-1, 0, 1)
                for iy in (-1, 0, 1)
                for iz in (-1, 0, 1)
            ):
                if (sx, sy, sz) == (0, 0, 0):
                    continue
                delta = (-sx, -sy, -sz)
                acc = acc + self.apply_neighbor_modes(delta, src_act_all[idx])
            return self.decode_target_modes(acc, cheb_self=cheb_all[13])

        assert self._self_weyl is not None
        out = self._self_weyl.apply(f_flat[13:14])[0].astype(
            np.result_type(arr.dtype, self.dtype), copy=True
        )
        for idx, (sx, sy, sz) in enumerate(
            (ix, iy, iz)
            for ix in (-1, 0, 1)
            for iy in (-1, 0, 1)
            for iz in (-1, 0, 1)
        ):
            if (sx, sy, sz) == (0, 0, 0):
                continue
            delta = (-sx, -sy, -sz)
            out = out + self.apply_neighbor_modes(delta, src_act_all[idx])
        return out

    def apply_grid(
        self,
        f_grid: np.ndarray,
        *,
        periodic: bool = False,
        list1_fold: List1Fold | None = None,
    ) -> np.ndarray:
        """Apply the 3D List 1 operator to a uniform ``(nx, ny, nz, q^3)`` grid.

        Amortizes the :math:`O(q^4)` box-level Chebyshev encoding and
        muted-mode removal once per box across all 26 neighbors, batches each
        neighbor offset into a single BLAS GEMM across all interacting box
        pairs, and performs one octant-folded PDE decode per target box.

        :arg f_grid: Nodal source densities of shape ``(nx, ny, nz, q^3)``.
        :arg periodic: If ``True``, wrap neighbor indices periodically;
            otherwise use free-space open boundaries.
        :arg list1_fold: Overrides the option of the same name in the config.
            The folded path keeps its own packed copy of the matrices, see
            ``list1_fold_bytes`` in :meth:`memory_report`.
        :returns: List 1 potentials of shape ``(nx, ny, nz, q^3)``.
        """
        with single_thread_blas():
            return self._apply_grid_body(
                f_grid, periodic=periodic, list1_fold=list1_fold
            )

    def _apply_grid_body(
        self,
        f_grid: np.ndarray,
        *,
        periodic: bool = False,
        list1_fold: List1Fold | None = None,
    ) -> np.ndarray:
        """Inner body of :meth:`apply_grid` run under single-threaded BLAS."""
        arr = np.asarray(f_grid)
        if arr.ndim != 4 or arr.shape[3] != self.n_q:
            raise ValueError(
                f"Expected f_grid shape (nx, ny, nz, {self.n_q}), got {arr.shape}"
            )
        nx, ny, nz, _ = arr.shape
        out_dt = np.result_type(arr.dtype, self.dtype)

        # 1. Single amortized O(q^4) encode across all boxes!
        src_act, cheb_raw = self.encode_source_boxes(arr)

        fold_opt = self.config.list1_fold if list1_fold is None else list1_fold
        if arr.size and folds_uniform_grid(
            fold_opt, quad_order=self.quad_order, n_boxes=nx * ny * nz
        ):
            u_fold = self.apply_folded_grid_modes(
                src_act, cheb_raw, periodic=periodic
            )
            if self.config.factoring_mode == "pde_conforming":
                u_fold = self.decode_target_modes(u_fold, cheb_self=cheb_raw)
            return np.ascontiguousarray(u_fold, dtype=out_dt)

        if self.config.factoring_mode == "pde_conforming":
            assert self._self_residual_core is not None
            # 2. Self-interaction residual in modal space (parity-blocked)
            u_modes = self._self_residual_core.apply(src_act).astype(
                out_dt, copy=True
            )

            # 3. Orbit-batched BLAS GEMM: ONLY 3 GEMMs across all 26 neighbors!
            for oid in range(3):
                orb = self.orbit_factors[oid]
                chunks: list[np.ndarray] = []
                meta_chunks: list[
                    tuple[
                        tuple[int, int, int],
                        tuple[slice, slice, slice] | None,
                        tuple[int, int, int],
                        int,
                        int,
                    ]
                ] = []
                for delta in self._offsets_by_orbit[oid]:
                    dx, dy, dz = delta
                    _, _, _, perm_idx, refl_mask = self._offset_meta[delta]
                    if periodic:
                        sub = np.roll(
                            np.roll(np.roll(src_act, dx, axis=0), dy, axis=1),
                            dz,
                            axis=2,
                        )
                        t_sl = None
                        shp = (nx, ny, nz)
                    else:
                        tx = slice(max(0, dx), nx + min(0, dx))
                        ty = slice(max(0, dy), ny + min(0, dy))
                        tz = slice(max(0, dz), nz + min(0, dz))
                        sx = slice(max(0, -dx), nx + min(0, -dx))
                        sy = slice(max(0, -dy), ny + min(0, -dy))
                        sz = slice(max(0, -dz), nz + min(0, -dz))
                        sub = src_act[sx, sy, sz, :]
                        if sub.size == 0:
                            continue
                        t_sl = (tx, ty, tz)
                        shp = (sub.shape[0], sub.shape[1], sub.shape[2])
                    sub_t = self._transform_src_modes_for_b3(
                        sub.reshape(-1, self.n_src_active), perm_idx, refl_mask
                    )
                    chunks.append(sub_t)
                    meta_chunks.append((delta, t_sl, shp, perm_idx, refl_mask))
                if not chunks:
                    continue
                x_all = np.ascontiguousarray(np.vstack(chunks))
                y_all = orb.apply(x_all)
                row_off = 0
                for _, t_sl, shp, perm_idx, refl_mask in meta_chunks:
                    cnt = shp[0] * shp[1] * shp[2]
                    y_sub = self._transform_tgt_modes_for_b3(
                        y_all[row_off : row_off + cnt], perm_idx, refl_mask
                    ).reshape(*shp, self.n_tgt_modes)
                    row_off += cnt
                    if t_sl is None:
                        u_modes += y_sub
                    else:
                        u_modes[t_sl[0], t_sl[1], t_sl[2], :] += y_sub

            # 4. Single amortized octant-folded PDE decode + particular solution
            return self.decode_target_modes(u_modes, cheb_self=cheb_raw)

        # exact_orbit mode: also batch all 26 neighbors into 3 canonical orbit GEMMs!
        assert self._self_weyl is not None
        out = (
            self._self_weyl.apply(arr.reshape(-1, self.n_q))
            .reshape(nx, ny, nz, self.n_q)
            .astype(out_dt, copy=True)
        )

        for oid in range(3):
            orb = self.orbit_factors[oid]
            chunks_ex: list[np.ndarray] = []
            meta_ex: list[
                tuple[
                    tuple[int, int, int],
                    tuple[slice, slice, slice] | None,
                    tuple[int, int, int],
                ]
            ] = []
            for delta in self._offsets_by_orbit[oid]:
                dx, dy, dz = delta
                _, _, _, perm_idx, refl_mask = self._offset_meta[delta]
                if periodic:
                    sub = np.roll(
                        np.roll(np.roll(src_act, dx, axis=0), dy, axis=1),
                        dz,
                        axis=2,
                    )
                    t_sl = None
                    shp = (nx, ny, nz)
                else:
                    tx = slice(max(0, dx), nx + min(0, dx))
                    ty = slice(max(0, dy), ny + min(0, dy))
                    tz = slice(max(0, dz), nz + min(0, dz))
                    sx = slice(max(0, -dx), nx + min(0, -dx))
                    sy = slice(max(0, -dy), ny + min(0, -dy))
                    sz = slice(max(0, -dz), nz + min(0, -dz))
                    sub = src_act[sx, sy, sz, :]
                    if sub.size == 0:
                        continue
                    t_sl = (tx, ty, tz)
                    shp = (sub.shape[0], sub.shape[1], sub.shape[2])
                chunks_ex.append(
                    self._transform_src_modes_for_b3(
                        sub.reshape(-1, self.n_src_active), perm_idx, refl_mask
                    )
                )
                meta_ex.append((delta, t_sl, shp))
            if not chunks_ex:
                continue
            x_all = np.ascontiguousarray(np.vstack(chunks_ex))
            y_all = orb.apply(x_all)
            row_off = 0
            for delta, t_sl, shp in meta_ex:
                cnt = shp[0] * shp[1] * shp[2]
                perm = self._offset_node_perm[delta]
                y_sub = y_all[row_off : row_off + cnt, :][:, perm].reshape(
                    *shp, self.n_q
                )
                row_off += cnt
                if t_sl is None:
                    out += y_sub
                else:
                    out[t_sl[0], t_sl[1], t_sl[2], :] += y_sub
        return out

    def apply_folded_grid_modes(
        self, src_act: np.ndarray, cheb_raw: np.ndarray, *, periodic: bool = False
    ) -> np.ndarray:
        """Apply the folded List 1 to the output of :meth:`encode_source_boxes`.

        :returns: PDE target modes ``(nx, ny, nz, M_tgt)`` in
            ``"pde_conforming"`` mode, the potential ``(nx, ny, nz, q^3)`` in
            ``"exact_orbit"`` mode.
        """
        from volumential.fmm._list1_grid_fold import get_grid_fold

        nx, ny, nz = src_act.shape[:3]
        fold = get_grid_fold(self, (nx, ny, nz), periodic)
        return fold.apply(src_act, cheb_raw)

    def __getstate__(self) -> dict[str, Any]:
        """Leave out the folded plans; the next folded apply builds them again."""
        return {**self.__dict__, "_grid_folds": {}}

    def memory_report(self) -> MemoryReport:
        """Return exact byte-level storage and compression ratios vs dense."""
        itemsize = int(self.dtype.itemsize)
        dense_one = self.n_q * self.n_q * itemsize
        dense_26 = 26 * dense_one
        dense_27 = 27 * dense_one

        cores_bytes = sum(o.nbytes for o in self.orbit_factors)
        if self.config.factoring_mode == "pde_conforming":
            assert (
                self._self_residual_core is not None
                and self._u_oct_by_par is not None
                and self._s_raw_oct_by_par is not None
            )
            self_bytes = self._self_residual_core.nbytes
            # Shared box-level operators: 1D Cheb mats, octant-folded U_pde,
            # particular solver (muted modes' self-residual folded in),
            # parity-blocked S_3 perm mats, muted block
            shared_bytes = (
                int(self.v_cheb_1d.nbytes + self.c_gl_to_cheb_1d.nbytes)
                + sum(int(u.nbytes) for u in self._u_oct_by_par)
                + sum(int(s.nbytes) for s in self._s_raw_oct_by_par)
                + sum(
                    int(blk.nbytes)
                    for blocks in self._a_perm_blocks
                    if blocks is not None
                    for _, _, blk in blocks
                )
                + sum(int(blk.nbytes) for _, _, blk in self._p_act_mut_blocks)
            )
        else:
            assert self._self_weyl is not None
            self_bytes = self._self_weyl.nbytes
            shared_bytes = int(
                self.v_cheb_1d.nbytes + self.c_gl_to_cheb_1d.nbytes
            ) + sum(int(blk.nbytes) for _, _, blk in self._p_act_mut_blocks)

        total_bytes = cores_bytes + self_bytes + shared_bytes
        return MemoryReport(
            quad_order=self.quad_order,
            n_q=self.n_q,
            n_src_active=self.n_src_active,
            n_muted_removed=self.n_muted_removed,
            n_tgt_modes=self.n_tgt_modes,
            orbit_ranks=(
                self.orbit_factors[0].rank,
                self.orbit_factors[1].rank,
                self.orbit_factors[2].rank,
            ),
            dense_26_neighbors_bytes=dense_26,
            dense_all_27_bytes=dense_27,
            factored_cores_bytes=cores_bytes,
            factored_self_bytes=self_bytes,
            shared_basis_bytes=shared_bytes,
            factored_total_bytes=total_bytes,
            neighbor_compression_ratio=dense_26 / max(cores_bytes, 1),
            total_compression_ratio=dense_27 / max(total_bytes, 1),
            list1_fold_bytes=retained_bytes(self._grid_folds),
        )


    def to_projected_payload(self) -> Any:
        """Pack this factored table into a cached ``ProjectedTablePayload``."""
        return _pack_projected_payload(self)

    @classmethod
    def from_projected_payload(
        cls, config: List1FactoredConfig, payload: Any
    ) -> List1FactoredTable:
        """Reconstruct a :class:`List1FactoredTable` from a cached payload."""
        return _unpack_projected_payload(cls, config, payload)


def build_list1_factored_table(
    config: List1FactoredConfig,
) -> List1FactoredTable:
    """Build a factored :math:`O(q^4)` 3D List 1 table directly from *config*.

    Constructs the 4 canonical :math:`B_3` interaction blocks (self, face,
    edge, vertex) using stabilizer-reduced exact builders and factors them
    according to *config*.
    """
    t_self, canon_neighbors = build_canonical_dense_list1_tables(
        config.quad_order,
        kernel=config.kernel,
        param=config.param,
        box_extent=config.box_extent,
    )
    return List1FactoredTable.from_canonical_tables(config, t_self, canon_neighbors)


def factor_near_field_table(
    table: Any,
    *,
    kernel: KernelKind = "laplace",
    param: float = 0.0,
    factoring_mode: FactoringMode = "pde_conforming",
    harm_deg: int | None = None,
    strip_muted: bool = True,
    svd_tol: float | None = 1.0e-13,
) -> List1FactoredTable:
    """Opt-in bridge factoring a 3D near-field interaction table.

    Wraps an existing 3D
    :class:`~volumential.tables.table.NearFieldInteractionTable`, extracting
    only the 4 same-level canonical :math:`B_3` blocks (self, face, edge,
    vertex) and returning a :class:`List1FactoredTable`.
    """
    if int(table.dim) != 3:
        raise ValueError(
            f"factor_near_field_table requires dim=3, got {table.dim!r}"
        )
    q = int(table.quad_order)
    h = float(table.source_box_extent)
    n_q = q**3

    # Map table node order to canonical lexicographic GL node order
    _, pts_01, _, _, _ = _unit_box_gl_grid_3d(q)
    pts_tbl = np.asarray(table.q_points, dtype=np.float64) / h
    # Match each canonical GL point to its index in table.q_points
    dists = np.linalg.norm(pts_01[:, None, :] - pts_tbl[None, :, :], axis=2)
    c_to_tbl = np.argmin(dists, axis=1)
    if float(np.max(dists[np.arange(n_q), c_to_tbl])) > 1.0e-12:
        raise ValueError(
            "NearFieldInteractionTable nodes do not match canonical 3D "
            "Gauss--Legendre grid"
        )

    entry_map = reduced_entry_map(table)
    raw_data = np.asarray(table.data)

    def _extract_case_matrix(qtr_vec: tuple[int, int, int]) -> np.ndarray:
        cid = int(table.case_indices[table.case_encode(qtr_vec)])
        if cid < 0:
            raise ValueError(f"Case vector {qtr_vec!r} not present in table gallery")
        # Full entry id layout: (cid * n_q + mode) * n_q + target
        full_ids = np.arange(cid * n_q * n_q, (cid + 1) * n_q * n_q, dtype=np.int64)
        if entry_map is not None:
            pos, signs = entry_map.positions_and_signs(full_ids)
            vals = raw_data[pos] * signs
        else:
            vals = raw_data[full_ids]
        raw = vals.reshape(n_q, n_q).T
        return np.ascontiguousarray(raw[np.ix_(c_to_tbl, c_to_tbl)])

    t_self = _extract_case_matrix((0, 0, 0))
    canon_neighbors = {
        (-1, 0, 0): _extract_case_matrix((-4, 0, 0)),
        (-1, -1, 0): _extract_case_matrix((-4, -4, 0)),
        (-1, -1, -1): _extract_case_matrix((-4, -4, -4)),
    }
    cfg = List1FactoredConfig(
        quad_order=q,
        kernel=kernel,
        param=param,
        box_extent=h,
        factoring_mode=factoring_mode,
        harm_deg=harm_deg,
        strip_muted=strip_muted,
        svd_tol=svd_tol,
    )
    return List1FactoredTable.from_canonical_tables(cfg, t_self, canon_neighbors)

