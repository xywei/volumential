# SPDX-License-Identifier: MIT
"""Brick-local List-2 cone CSRs and ExpM2L/TaylorM2L operators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.out_of_core import INT32_MAX
from volumential.fmm.ooc_far_field._morton import EngineKind
from volumential.fmm.ooc_far_field._planner import _n_modes_for_order


@dataclass
class _ConeCSRChunk:
    """Chunk-local ``int32`` CSR for one directional List-2 cone."""

    starts: np.ndarray  # int32, (n_tgt + 1,)
    sbox: np.ndarray  # int32, (n_pairs,) in [0, n_src)
    cid: np.ndarray  # int32, (n_pairs,) in [0, n_cids)
    n_pairs: int

def _build_brick_list2_cone_csrs(
    tgt_coords: np.ndarray,
    src_coords: np.ndarray,
    *,
    dim: int,
    level: int,
    engine_kind: EngineKind = "exp_m2l",
) -> tuple[_ConeCSRChunk, ...]:
    """Build exact chunk-local ``int32`` 2d-cone List-2 CSR for a level brick.

    Every target ``t`` in ``tgt_coords`` (shape ``(n_tgt, dim)``) interacts
    with every source ``s`` in ``src_coords`` (shape ``(n_src, dim)``) whose
    parent is a colleague of ``t``'s parent and ``||c_t - c_s||_inf >= 2``.
    Works with arbitrary ``int64`` global coordinates (including ``1T`` DOFs)
    via a local bounding-box grid LUT of size ``O(n_src)`` (zero global array!).
    """
    n_tgt = int(tgt_coords.shape[0])
    n_src = int(src_coords.shape[0])
    n_cones = 2 * dim
    if n_tgt == 0 or n_src == 0:
        z_st = np.zeros(n_tgt + 1, dtype=np.int32)
        empty = np.empty(0, dtype=np.int32)
        return tuple(_ConeCSRChunk(z_st, empty, empty, 0) for _ in range(n_cones))

    if engine_kind == "exp_m2l" and dim == 3:
        from volumential.fmm.exp_m2l import canonical_list2_cone_tables

        _, cone_lut, cid_lut = canonical_list2_cone_tables()
    else:
        from volumential.fmm.taylor_m2l.operators import (
            canonical_list2_cone_tables as taylor_cone_tables,
        )

        _, cone_lut, cid_lut = taylor_cone_tables(dim=dim)

    # Local dense bounding box of src_coords -> O(n_src) exact O(1) lookup!
    lo = src_coords.min(axis=0)
    hi = src_coords.max(axis=0)
    span = (hi - lo + 1).astype(np.int64)
    grid_shape = tuple(int(x) for x in span)
    src_grid = np.full(grid_shape, -1, dtype=np.int32)
    rel_src = src_coords - lo[None, :]
    if dim == 3:
        src_grid[rel_src[:, 0], rel_src[:, 1], rel_src[:, 2]] = np.arange(
            n_src, dtype=np.int32
        )
    else:
        src_grid[rel_src[:, 0], rel_src[:, 1]] = np.arange(n_src, dtype=np.int32)

    # Parity-indexed List-2 offsets c_s = c_t + off -> diff = c_t - c_s = -off
    from volumential._runtime.traversal import _list2_offset_table

    off_tbl = _list2_offset_table(dim)  # (2^d, n_slots, d)
    n_slots = int(off_tbl.shape[1])

    # Pre-classify each (par_idx, slot) into (cone_id, cid)
    par_cones = np.empty((1 << dim, n_slots), dtype=np.int32)
    par_cids = np.empty((1 << dim, n_slots), dtype=np.int32)
    for pidx in range(1 << dim):
        diff = -off_tbl[pidx]  # c_t - c_s
        if dim == 3:
            packed = ((diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)) * 7 + (diff[:, 2] + 3)
        else:
            packed = (diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)
        par_cones[pidx] = cone_lut[packed]
        par_cids[pidx] = cid_lut[packed]

    # Compute target parity indices
    t_par = np.zeros(n_tgt, dtype=np.int32)
    for ax in range(dim):
        t_par |= (tgt_coords[:, ax] & 1).astype(np.int32) << ax

    # Vectorized lookup per parity group (at most 8 groups in 3D!)
    cone_t_lists: list[list[np.ndarray]] = [[] for _ in range(n_cones)]
    cone_s_lists: list[list[np.ndarray]] = [[] for _ in range(n_cones)]
    cone_c_lists: list[list[np.ndarray]] = [[] for _ in range(n_cones)]

    lim_hi = span
    rel_tgt = tgt_coords - lo[None, :]
    for pidx in range(1 << dim):
        t_idx = np.flatnonzero(t_par == pidx).astype(np.int32)
        if t_idx.size == 0:
            continue
        rt = rel_tgt[t_idx]  # (nt_p, d)
        offs_p = off_tbl[pidx].astype(np.int64)  # (n_slots, d)
        cand = rt[:, None, :] + offs_p[None, :, :]  # (nt_p, n_slots, d)
        in_b = np.all((cand >= 0) & (cand < lim_hi[None, None, :]), axis=2)
        ti_loc, sl_loc = np.nonzero(in_b)
        if ti_loc.size == 0:
            continue
        c_hit = cand[ti_loc, sl_loc]
        if dim == 3:
            s_hit = src_grid[c_hit[:, 0], c_hit[:, 1], c_hit[:, 2]]
        else:
            s_hit = src_grid[c_hit[:, 0], c_hit[:, 1]]
        found = s_hit >= 0
        if not bool(np.any(found)):
            continue
        t_found = t_idx[ti_loc[found]]
        s_found = s_hit[found]
        sl_found = sl_loc[found]
        cn_found = par_cones[pidx, sl_found]
        ci_found = par_cids[pidx, sl_found]
        for cone_id in range(n_cones):
            cm = cn_found == cone_id
            if bool(np.any(cm)):
                cone_t_lists[cone_id].append(t_found[cm])
                cone_s_lists[cone_id].append(s_found[cm])
                cone_c_lists[cone_id].append(ci_found[cm])

    chunks: list[_ConeCSRChunk] = []
    for cone_id in range(n_cones):
        if not cone_t_lists[cone_id]:
            chunks.append(
                _ConeCSRChunk(
                    starts=np.zeros(n_tgt + 1, dtype=np.int32),
                    sbox=np.empty(0, dtype=np.int32),
                    cid=np.empty(0, dtype=np.int32),
                    n_pairs=0,
                )
            )
            continue
        ct = np.concatenate(cone_t_lists[cone_id])
        cs = np.concatenate(cone_s_lists[cone_id])
        cc = np.concatenate(cone_c_lists[cone_id])
        if ct.size > INT32_MAX:
            raise OverflowError(
                f"cone {cone_id} List-2 pairs ({ct.size}) exceeds INT32_MAX"
            )
        ord_t = np.argsort(ct, kind="stable")
        ct_s = ct[ord_t]
        cs_s = np.ascontiguousarray(cs[ord_t], dtype=np.int32)
        cc_s = np.ascontiguousarray(cc[ord_t], dtype=np.int32)
        cnts = np.bincount(ct_s, minlength=n_tgt)
        starts = np.zeros(n_tgt + 1, dtype=np.int32)
        np.cumsum(cnts, out=starts[1:])
        chunks.append(
            _ConeCSRChunk(starts=starts, sbox=cs_s, cid=cc_s, n_pairs=int(cs_s.size))
        )
    return tuple(chunks)

def _walsh_hadamard_signs(dim: int, dtype: np.dtype[Any]) -> np.ndarray:
    """Return ``(2^d, 2^d)`` Walsh--Hadamard sign matrix ``(-1)^popcount(k&c)``."""
    n = 1 << int(dim)
    out = np.empty((n, n), dtype=dtype)
    for k in range(n):
        for c in range(n):
            out[k, c] = -1.0 if ((k & c).bit_count() & 1) else 1.0
    return out

class _HierarchicalLevelOperators:
    """Cached exact per-level FMM operators for ``exp_m2l`` or ``taylor_m2l``."""

    def __init__(
        self,
        *,
        engine_kind: EngineKind,
        dim: int,
        kernel_type: str,
        kappa: float,
        order: int,
        tol: float,
        root_extent: float,
        quad_order: int,
        dtype: np.dtype[Any],
        use_native_c: bool,
    ) -> None:
        self.engine_kind = engine_kind
        self.dim = int(dim)
        self.n_orth = 1 << self.dim
        self.kernel_type = str(kernel_type).lower()
        self.kappa = float(kappa)
        self.order = int(order)
        self.tol = float(tol)
        self.root_extent = float(root_extent)
        self.quad_order = int(quad_order)
        self.dtype = np.dtype(dtype)
        self.use_native_c = bool(use_native_c and native_c_available())

        if self.engine_kind == "exp_m2l" and self.dim != 3:
            raise ValueError("engine_kind='exp_m2l' supports dim=3 only")
        if self.kernel_type not in ("laplace", "yukawa"):
            raise ValueError(
                f"unsupported kernel_type={kernel_type!r}; "
                "expected 'laplace' or 'yukawa'"
            )

        self.n_modes = _n_modes_for_order(self.order, self.dim, pde_order=2)
        self.wh_signs = _walsh_hadamard_signs(self.dim, self.dtype)

        # Caches keyed by level
        self._p2m_l2p_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._m2m_cache: dict[
            int, tuple[np.ndarray, np.ndarray, list[np.ndarray]]
        ] = {}
        self._exp_m2l_ops_cache: dict[int, dict[str, Any]] = {}
        self._taylor_m2l_ops_cache: dict[int, dict[str, Any]] = {}

    def get_p2m_l2p(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(p2m_mat (q^d, n_modes), l2p_mat (n_modes, q^d))``."""
        cached = self._p2m_l2p_cache.get(level)
        if cached is not None:
            return cached
        q = self.quad_order
        d = self.dim
        xi_1d, _ = leggauss(q)
        xi_u = 0.5 * xi_1d
        grid = np.stack(
            [g.ravel() for g in np.meshgrid(*([xi_u] * d), indexing="ij")], axis=0
        )
        b_l = self.root_extent * (0.5**level)
        if self.engine_kind == "exp_m2l":
            from volumential.fmm.exp_m2l import eval_regular_solid_harmonics

            r_mat = eval_regular_solid_harmonics(
                self.order,
                grid[0],
                grid[1],
                grid[2],
                kappa_b=self.kappa * b_l,
            )  # (q^3, n_sh)
            p2m = np.ascontiguousarray(r_mat, dtype=self.dtype)
            l2p = np.ascontiguousarray(r_mat.T, dtype=self.dtype)
        else:
            from volumential.fmm.taylor_m2l.basis import (
                build_taylor_basis,
                eval_taylor_basis,
                parse_taylor_kernel,
            )

            pk = parse_taylor_kernel(
                kernel_type=self.kernel_type, kappa=self.kappa, dim=d
            )
            bas = build_taylor_basis(
                self.order,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_l),
                dim=d,
            )
            b_mat = eval_taylor_basis(bas, *(grid[ax] for ax in range(d)))
            p2m = np.ascontiguousarray(b_mat, dtype=self.dtype)
            l2p = np.ascontiguousarray(b_mat.T, dtype=self.dtype)
        self._p2m_l2p_cache[level] = (p2m, l2p)
        return p2m, l2p

    def _get_m2m_data(
        self, child_level: int
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Return ``(t_m2m (n_m, n_m), mode_parities, parity_groups)``."""
        cached = self._m2m_cache.get(child_level)
        if cached is not None:
            return cached
        b_child = self.root_extent * (0.5**child_level)
        if self.engine_kind == "exp_m2l":
            from volumential.fmm.exp_m2l import (
                _sh_mode_parities,
                build_octant_m2m_matrix,
            )

            t_m2m = np.ascontiguousarray(
                build_octant_m2m_matrix(
                    self.order, kappa_b_child=self.kappa * b_child
                ),
                dtype=self.dtype,
            )
            pars = np.asarray(_sh_mode_parities(self.order), dtype=np.int32)
        else:
            from volumential.fmm.taylor_m2l.basis import (
                build_taylor_basis,
                build_taylor_octant_m2m,
                parse_taylor_kernel,
            )

            pk = parse_taylor_kernel(
                kernel_type=self.kernel_type, kappa=self.kappa, dim=self.dim
            )
            t_m2m = np.ascontiguousarray(
                build_taylor_octant_m2m(
                    self.order,
                    pde_order=pk.pde_order,
                    sigma_child=pk.sigma_at_extent(b_child),
                    dim=self.dim,
                ),
                dtype=self.dtype,
            )
            bas = build_taylor_basis(
                self.order,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_child),
                dim=self.dim,
            )
            pars = np.asarray(bas.parities, dtype=np.int32)
        groups = [
            np.flatnonzero(pars == g).astype(np.int32) for g in range(self.n_orth)
        ]
        self._m2m_cache[child_level] = (t_m2m, pars, groups)
        return t_m2m, pars, groups

    def apply_p2m(self, leaf_weights: np.ndarray, level: int) -> np.ndarray:
        """Apply exact P2M: ``(n_boxes, q^d) -> (n_boxes, n_modes)``."""
        p2m, _ = self.get_p2m_l2p(level)
        return np.ascontiguousarray(leaf_weights @ p2m, dtype=self.dtype)

    def apply_l2p(self, leaf_locals: np.ndarray, level: int) -> np.ndarray:
        """Apply exact L2P: ``(n_boxes, n_modes) -> (n_boxes, q^d)``."""
        _, l2p = self.get_p2m_l2p(level)
        return np.ascontiguousarray(leaf_locals @ l2p, dtype=self.dtype)

    def apply_m2m_uniform_morton(
        self, mp_child: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Exact 8x Walsh--Hadamard M2M on Morton-ordered full children.

        Input ``mp_child`` has shape ``(n_parents * 2^d, n_modes)`` in Morton
        order (where Morton child slot ``m = cx_bit | (cy_bit << 1) | (cz_bit << 2)``
        maps to canonical octant flip mask ``oct = (2^d - 1) ^ m``).
        Returns ``mp_parent`` of shape ``(n_parents, n_modes)``.
        """
        n_orth = self.n_orth
        n_par = int(mp_child.shape[0]) // n_orth
        t_m2m, _, groups = self._get_m2m_data(child_level)
        # Reorder Morton children m=0..2^d-1 to flip-mask oct=(2^d-1)^m
        # (since oct_bit_a = 1 - coord_bit_a). Simply reversing axis 1!
        ch_by_oct = mp_child.reshape((n_par, n_orth, self.n_modes))[:, ::-1, :]
        # Walsh-Hadamard transform across octants: (n_par, n_orth, n_modes)
        wh_buf = np.einsum("kc,pcm->pkm", self.wh_signs, ch_by_oct, optimize=True)
        mp_parent = np.zeros((n_par, self.n_modes), dtype=self.dtype)
        for g_out in range(n_orth):
            rows = groups[g_out]
            if rows.size == 0:
                continue
            acc = np.zeros((n_par, rows.size), dtype=self.dtype)
            for g_in in range(n_orth):
                cols = groups[g_in]
                if cols.size == 0:
                    continue
                k = g_in ^ g_out
                block = t_m2m[np.ix_(rows, cols)]
                acc += wh_buf[:, k, cols] @ block.T
            mp_parent[:, rows] = acc
        return mp_parent

    def apply_l2l_uniform_morton(
        self, loc_parent: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Exact adjoint 8x Walsh--Hadamard L2L onto Morton-ordered children.

        Input ``loc_parent`` has shape ``(n_parents, n_modes)``.
        Returns ``loc_child`` of shape ``(n_parents * 2^d, n_modes)`` in Morton
        order.
        """
        n_orth = self.n_orth
        n_par = int(loc_parent.shape[0])
        t_m2m, _, groups = self._get_m2m_data(child_level)
        wh_loc = np.zeros((n_par, n_orth, self.n_modes), dtype=self.dtype)
        for g_in in range(n_orth):
            cols = groups[g_in]
            if cols.size == 0:
                continue
            for g_out in range(n_orth):
                rows = groups[g_out]
                if rows.size == 0:
                    continue
                k = g_in ^ g_out
                block = t_m2m[np.ix_(rows, cols)]
                wh_loc[:, k, cols] = loc_parent[:, rows] @ block
        ch_by_oct = np.einsum("kc,pkm->pcm", self.wh_signs, wh_loc, optimize=True)
        # Reverse flip-mask back to Morton order m = (2^d - 1) ^ oct
        return np.ascontiguousarray(
            ch_by_oct[:, ::-1, :].reshape((n_par * n_orth, self.n_modes)),
            dtype=self.dtype,
        )

    def _get_exp_m2l_host_ops(self, level: int) -> dict[str, Any]:
        """Build/cache exact host ExpM2L operators for *level*."""
        cached = self._exp_m2l_ops_cache.get(level)
        if cached is not None:
            return cached
        from volumential.fmm.exp_m2l import (
            build_exp_m2l_quadrature,
            build_m2e_e2l_operators,
            build_wigner_axis_rotations,
        )

        b_l = self.root_extent * (0.5**level)
        kb = self.kappa * b_l
        rule = build_exp_m2l_quadrature(self.tol, kappa_b=kb)
        m2e = build_m2e_e2l_operators(self.order, rule)
        w_z2y, w_z2x, w_y2z, w_x2z = build_wigner_axis_rotations(self.order)

        # Reuse exact precomputed per-cone complex shift matrices phi[cid, mu]
        phi_re_list = [
            np.ascontiguousarray(a, dtype=self.dtype) for a in rule.shift_re_by_cone
        ]
        phi_im_list = [
            np.ascontiguousarray(a, dtype=self.dtype) for a in rule.shift_im_by_cone
        ]

        # Build dense radial M2E matrices per ring j: (n_ch, n_sh) -> even & odd
        n_lam = int(m2e.n_lam)
        n_ch = int(m2e.n_ch)
        n_sh = int(m2e.n_sh)
        rad_even_dense = np.zeros((n_lam, n_ch, n_sh), dtype=self.dtype)
        rad_odd_dense = np.zeros((n_lam, n_ch, n_sh), dtype=self.dtype)
        for ch in range(n_ch):
            for r in range(m2e.k_rad_even):
                col = int(m2e.rad_even_col[ch, r])
                rad_even_dense[:, ch, col] += m2e.rad_even_val[ch, :, r].astype(
                    self.dtype
                )
            for r in range(m2e.k_rad_odd):
                col = int(m2e.rad_odd_col[ch, r])
                rad_odd_dense[:, ch, col] += m2e.rad_odd_val[ch, :, r].astype(
                    self.dtype
                )

        # Per-ring mode slices for vectorized BLAS azimuthal transforms
        ring_slices_by_axis: list[list[slice]] = []
        for ax in range(3):
            rom = rule.ring_of_mode_by_axis[ax]
            slices: list[slice] = []
            for j in range(n_lam):
                idx = np.flatnonzero(rom == j)
                slices.append(
                    slice(int(idx[0]), int(idx[-1]) + 1)
                    if idx.size > 0
                    else slice(0, 0)
                )
            ring_slices_by_axis.append(slices)

        data = {
            "b_l": b_l,
            "inv_b": float(1.0 / (4.0 * math.pi * b_l)),
            "rule": rule,
            "m2e": m2e,
            "w_z2y": np.ascontiguousarray(w_z2y, dtype=self.dtype),
            "w_z2x": np.ascontiguousarray(w_z2x, dtype=self.dtype),
            "w_y2z": np.ascontiguousarray(w_y2z, dtype=self.dtype),
            "w_x2z": np.ascontiguousarray(w_x2z, dtype=self.dtype),
            "rad_pos_flat": np.ascontiguousarray(
                (rad_even_dense + rad_odd_dense).reshape((n_lam * n_ch, n_sh)).T
            ),
            "rad_neg_flat": np.ascontiguousarray(
                (rad_even_dense - rad_odd_dense).reshape((n_lam * n_ch, n_sh)).T
            ),
            "ch_re_idx": np.asarray(m2e.ch_re_idx, dtype=np.int32),
            "ch_im_idx": np.asarray(m2e.ch_im_idx, dtype=np.int32),
            "ch_is_imag": np.asarray(m2e.ch_is_imag, dtype=np.int32),
            "az_m2e_re": tuple(
                np.ascontiguousarray(a, dtype=self.dtype)
                for a in m2e.az_m2e_re_by_axis
            ),
            "az_m2e_im": tuple(
                np.ascontiguousarray(a, dtype=self.dtype)
                for a in m2e.az_m2e_im_by_axis
            ),
            "az_e2l": tuple(
                np.ascontiguousarray(a, dtype=self.dtype) for a in m2e.az_e2l_by_axis
            ),
            "rad_e2l_val": np.ascontiguousarray(m2e.rad_e2l_val, dtype=self.dtype),
            "sh_to_ch": np.asarray(m2e.sh_to_ch, dtype=np.int32),
            "sh_z_par": np.asarray(m2e.sh_z_par, dtype=self.dtype),
            "phi_re": tuple(phi_re_list),
            "phi_im": tuple(phi_im_list),
            "ring_slices": tuple(ring_slices_by_axis),
        }
        self._exp_m2l_ops_cache[level] = data
        return data

    def _get_taylor_m2l_host_ops(self, level: int) -> dict[str, Any]:
        """Build/cache exact host TaylorM2L ``monomial_exp`` ops for *level*."""
        cached = self._taylor_m2l_ops_cache.get(level)
        if cached is not None:
            return cached
        from volumential.fmm.taylor_m2l.basis import (
            build_taylor_axis_swaps,
            parse_taylor_kernel,
        )
        from volumential.fmm.taylor_m2l.operators import (
            CONE_AXIS,
            build_monomial_exp_operators,
            canonical_list2_cone_tables,
        )

        b_l = self.root_extent * (0.5**level)
        ops = build_monomial_exp_operators(
            self.order,
            kind=self.kernel_type,
            tol=self.tol,
            box_extent=b_l,
            kappa=self.kappa,
            dim=self.dim,
        )
        pk = parse_taylor_kernel(
            kernel_type=self.kernel_type, kappa=self.kappa, dim=self.dim
        )
        swaps = build_taylor_axis_swaps(
            self.order,
            pde_order=pk.pde_order,
            sigma_b=pk.sigma_at_extent(b_l),
            dim=self.dim,
        )
        if self.dim == 3:
            w_z2y, w_z2x, _, _ = swaps
            w_swaps = (
                None,
                np.ascontiguousarray(w_z2y, dtype=self.dtype),
                np.ascontiguousarray(w_z2x, dtype=self.dtype),
            )
            w_inv_swaps = (
                None,
                np.ascontiguousarray(w_z2y.T, dtype=self.dtype),
                np.ascontiguousarray(w_z2x.T, dtype=self.dtype),
            )
        else:
            w_y2x, _ = swaps
            w_swaps = (None, np.ascontiguousarray(w_y2x, dtype=self.dtype))
            w_inv_swaps = (None, np.ascontiguousarray(w_y2x.T, dtype=self.dtype))

        # Materialize compact dense c2f (n_f, n_modes) and f2c (n_modes, n_f)
        n_modes = int(ops.basis.n_modes)
        n_gamma = int(ops.n_gamma)
        n_rad = int(ops.n_rad_slots)
        n_m = int(ops.n_m)
        n_ch_p = 2 * n_m
        n_f = n_gamma * n_rad * n_ch_p

        c2f_dense = np.zeros((n_f, n_modes), dtype=self.dtype)
        for k in range(ops.c2f_val.shape[0]):
            cols = ops.c2f_col[k]
            vals = ops.c2f_val[k]
            nz = vals != 0.0
            rows = np.flatnonzero(nz)
            c2f_dense[rows, cols[rows]] += vals[rows].astype(self.dtype)

        f2c_dense = np.zeros((n_modes, n_f), dtype=self.dtype)
        for k in range(ops.f2c_val.shape[0]):
            cols = ops.f2c_col[k]
            vals = ops.f2c_val[k]
            nz = vals != 0.0
            rows = np.flatnonzero(nz)
            f2c_dense[rows, cols[rows]] += vals[rows].astype(self.dtype)

        # Precompute exact T2E & E2T radial tables across (n_lam, n_rad, n_m)
        rule = ops.rule
        n_lam = int(rule.n_lam)
        lam_r = np.asarray(ops.lam_rho, dtype=np.float64)
        s_r = np.asarray(ops.s_rho, dtype=np.float64)
        rw = np.asarray(ops.rad_weights, dtype=np.float64)

        # Precompute exact T2E & E2T radial matrices across (n_lam, n_m, n_rad):
        # Slot s in f_buf/f_loc is descending in r (s = n_rad - 1 - r), so
        # r_pow = [n_rad-1, ..., 0]. Only terms with m + 2*r <= p are valid!
        r_pow = np.arange(n_rad - 1, -1, -1, dtype=np.int64)  # descending!
        m_arr = np.arange(n_m, dtype=np.int64)
        p_ord = int(self.order)
        # Power table lam_mr[j, s, m] = lam_r[j]**(m + 2*r_pow[s]) if valid else 0
        deg_sm = 2 * r_pow[:, None] + m_arr[None, :]  # (n_rad, n_m)
        valid_sm = deg_sm <= p_ord
        if self.dim < 3:
            valid_sm = valid_sm & (m_arr[None, :] < 2)
        safe_deg = np.where(valid_sm, deg_sm, 0)
        lam_jsm = np.where(
            valid_sm[None, :, :],
            lam_r[:, None, None] ** safe_deg[None, :, :],
            0.0,
        )  # (n_lam, n_rad, n_m)
        lam_js_ch = np.concatenate(
            [lam_jsm, lam_jsm], axis=2
        )  # (n_lam, n_rad, 2*n_m)

        # Precompute exact azimuthal trig matrices per axis and ring!
        # In TaylorM2L, channel c in 0..n_m-1 is cos(m*phi), n_m+m is sin(m*phi),
        # with even m -> real part, odd m -> imag part!
        az_t2e_re_by_ax: list[np.ndarray] = []
        az_t2e_im_by_ax: list[np.ndarray] = []
        az_e2t_re_by_ax: list[np.ndarray] = []
        az_e2t_im_by_ax: list[np.ndarray] = []
        ring_slices_by_ax: list[list[slice]] = []
        ev_m = np.arange(0, n_m, 2, dtype=np.int32)
        od_m = np.arange(1, n_m, 2, dtype=np.int32)
        ev_ch = np.concatenate([ev_m, n_m + ev_m[ev_m > 0]]).astype(np.int32)
        od_ch = np.concatenate([od_m, n_m + od_m]).astype(np.int32)

        for ax in range(self.dim):
            phi = np.asarray(rule.phi_mode_by_axis[ax], dtype=np.float64)
            n_exp = int(phi.size)
            rom = rule.ring_of_mode_by_axis[ax]
            slices: list[slice] = []
            for j in range(n_lam):
                idx = np.flatnonzero(rom == j)
                slices.append(
                    slice(int(idx[0]), int(idx[-1]) + 1)
                    if idx.size > 0
                    else slice(0, 0)
                )
            ring_slices_by_ax.append(slices)

            # T2E: w_re[mu] = sum_{m even} (c_cos*cos(m*phi) + c_sin*sin(m*phi))
            #      w_im[mu] = sum_{m odd}  (c_cos*cos(m*phi) + c_sin*sin(m*phi))
            a_re = np.empty((n_exp, ev_ch.size), dtype=self.dtype)
            for idx_c, ch in enumerate(ev_ch):
                if ch < n_m:
                    a_re[:, idx_c] = np.cos(int(ch) * phi)
                else:
                    a_re[:, idx_c] = np.sin(int(ch - n_m) * phi)
            a_im = np.empty((n_exp, od_ch.size), dtype=self.dtype)
            for idx_c, ch in enumerate(od_ch):
                if ch < n_m:
                    a_im[:, idx_c] = np.cos(int(ch) * phi)
                else:
                    a_im[:, idx_c] = np.sin(int(ch - n_m) * phi)
            az_t2e_re_by_ax.append(np.ascontiguousarray(a_re))
            az_t2e_im_by_ax.append(np.ascontiguousarray(a_im))

            wm = np.asarray(rule.weight_mode_by_axis[ax], dtype=np.float64)
            e_re = np.empty((n_exp, n_m), dtype=self.dtype)
            e_im = np.empty((n_exp, n_m), dtype=self.dtype)
            for m in range(n_m):
                e_re[:, m] = wm * np.cos(m * phi)
                e_im[:, m] = wm * np.sin(m * phi)
            az_e2t_re_by_ax.append(np.ascontiguousarray(e_re))
            az_e2t_im_by_ax.append(np.ascontiguousarray(e_im))

        # Precompute exact per-cone complex shift tables phi[cid, mu].
        # canonical_list2_cone_tables returns cone_local_offsets already mapped
        # into local cone frame (du, [dv], dd) with primary axis dd >= 2 last!
        cone_offs, _, _ = canonical_list2_cone_tables(dim=self.dim)
        n_cones = 2 * self.dim
        phi_re_list: list[np.ndarray] = []
        phi_im_list: list[np.ndarray] = []
        for cone_id in range(n_cones):
            ax = CONE_AXIS[cone_id]
            offs = cone_offs[cone_id]
            if self.dim == 3:
                d_u, d_v, d_pri = offs[:, 0], offs[:, 1], offs[:, 2]
            else:
                d_u, d_v, d_pri = offs[:, 0], np.zeros_like(offs[:, 0]), offs[:, 1]
            lam_m_ax = np.asarray(rule.lam_mode_by_axis[ax], dtype=np.float64)
            s_m_ax = np.asarray(rule.s_mode_by_axis[ax], dtype=np.float64)
            phi_m_ax = np.asarray(rule.phi_mode_by_axis[ax], dtype=np.float64)
            decay = np.exp(-d_pri[:, None] * s_m_ax[None, :])
            phase = lam_m_ax[None, :] * (
                d_u[:, None] * np.cos(phi_m_ax)[None, :]
                + d_v[:, None] * np.sin(phi_m_ax)[None, :]
            )
            phi_re_list.append(
                np.ascontiguousarray(decay * np.cos(phase), dtype=self.dtype)
            )
            phi_im_list.append(
                np.ascontiguousarray(decay * np.sin(phase), dtype=self.dtype)
            )

        data = {
            "ops": ops,
            "b_l": b_l,
            "n_gamma": n_gamma,
            "n_rad": n_rad,
            "n_m": n_m,
            "n_ch_p": n_ch_p,
            "n_lam": n_lam,
            "n_f": n_f,
            "w_swaps": w_swaps,
            "w_inv_swaps": w_inv_swaps,
            "c2f_t": np.ascontiguousarray(c2f_dense.T, dtype=self.dtype),
            "f2c_t": np.ascontiguousarray(f2c_dense.T, dtype=self.dtype),
            "lam_jsm": np.ascontiguousarray(lam_jsm, dtype=self.dtype),
            "lam_js_ch": np.ascontiguousarray(lam_js_ch, dtype=self.dtype),
            "s_r": np.ascontiguousarray(s_r, dtype=self.dtype),
            "rad_weights": np.ascontiguousarray(rw, dtype=self.dtype),
            "ev_m": ev_m,
            "od_m": od_m,
            "ev_ch": ev_ch,
            "od_ch": od_ch,
            "az_t2e_re": tuple(az_t2e_re_by_ax),
            "az_t2e_im": tuple(az_t2e_im_by_ax),
            "az_e2t_re": tuple(az_e2t_re_by_ax),
            "az_e2t_im": tuple(az_e2t_im_by_ax),
            "ring_slices": tuple(ring_slices_by_ax),
            "phi_re": tuple(phi_re_list),
            "phi_im": tuple(phi_im_list),
            "global_scale": float(ops.global_scale),
            "monopole_const": float(ops.monopole_const),
            "monopole_b_norm": float(ops.monopole_b_norm),
        }
        self._taylor_m2l_ops_cache[level] = data
        return data

    def _run_e2e_host(
        self,
        w_re: np.ndarray,
        w_im: np.ndarray,
        phi_re: np.ndarray,
        phi_im: np.ndarray,
        cone_csr: _ConeCSRChunk,
        n_tgt: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Execute diagonal complex E2E shift-accumulate on CPU (C or NumPy)."""
        n_exp = int(w_re.shape[1])
        v_re = np.zeros((n_tgt, n_exp), dtype=self.dtype)
        v_im = np.zeros((n_tgt, n_exp), dtype=self.dtype)
        if cone_csr.n_pairs == 0 or n_tgt == 0:
            return v_re, v_im
        if self.use_native_c:
            from volumential.fmm._exp_m2l_native_c import _run_exp_e2e_csr_native_c

            _run_exp_e2e_csr_native_c(
                w_re,
                w_im,
                phi_re,
                phi_im,
                cone_csr.starts,
                cone_csr.sbox,
                cone_csr.cid,
                v_re,
                v_im,
                use_fp16_storage=False,
            )
            return v_re, v_im

        # Vectorized NumPy fallback grouped by cid (at most 98 shifts -> fast!)
        sbox = cone_csr.sbox
        cids = cone_csr.cid
        t_ids = np.repeat(np.arange(n_tgt, dtype=np.int32), np.diff(cone_csr.starts))
        # Group by target or chunk pairs to keep peak scratch bounded!
        chunk_p = 4096
        for p0 in range(0, cone_csr.n_pairs, chunk_p):
            p1 = min(cone_csr.n_pairs, p0 + chunk_p)
            ts = t_ids[p0:p1]
            ss = sbox[p0:p1]
            cs = cids[p0:p1]
            wr = w_re[ss]
            wi = w_im[ss]
            pr = phi_re[cs]
            pi = phi_im[cs]
            np.add.at(v_re, ts, pr * wr - pi * wi)
            np.add.at(v_im, ts, pr * wi + pi * wr)
        return v_re, v_im

    def apply_m2l_brick(
        self,
        mp_src: np.ndarray,
        cone_csrs: tuple[_ConeCSRChunk, ...],
        loc_tgt: np.ndarray,
        level: int,
    ) -> None:
        """Apply exact 2d-cone M2L from ``mp_src`` into ``loc_tgt``."""
        if all(c.n_pairs == 0 for c in cone_csrs) or loc_tgt.shape[0] == 0:
            return
        if self.engine_kind == "exp_m2l":
            self._apply_exp_m2l_brick(mp_src, cone_csrs, loc_tgt, level)
        else:
            self._apply_taylor_m2l_brick(mp_src, cone_csrs, loc_tgt, level)

    def _apply_exp_m2l_brick(
        self,
        mp_src: np.ndarray,
        cone_csrs: tuple[_ConeCSRChunk, ...],
        loc_tgt: np.ndarray,
        level: int,
    ) -> None:
        """Exact 6-cone ``M2E -> E2E -> E2L`` matching ``ExpM2LFarFieldEngine``."""
        op = self._get_exp_m2l_host_ops(level)
        n_src = int(mp_src.shape[0])
        n_tgt = int(loc_tgt.shape[0])
        n_lam = int(op["m2e"].n_lam)
        n_ch = int(op["m2e"].n_ch)
        ch_re = op["ch_re_idx"]
        ch_im = op["ch_im_idx"]
        ch_is_imag = op["ch_is_imag"]
        rad_e2l_val = op["rad_e2l_val"]  # (n_sh, n_lam)
        sh_to_ch = op["sh_to_ch"]
        sh_z_par = op["sh_z_par"]
        inv_b = op["inv_b"]

        for ax in range(3):
            c_pos_id = 2 * ax
            c_neg_id = 2 * ax + 1
            has_pos = cone_csrs[c_pos_id].n_pairs > 0
            has_neg = cone_csrs[c_neg_id].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            if ax == 0:
                mp_frame = mp_src
            elif ax == 1:
                mp_frame = mp_src @ op["w_z2y"].T
            else:
                mp_frame = mp_src @ op["w_z2x"].T

            # Radial M2E via two BLAS GEMMs
            c_pos = (mp_frame @ op["rad_pos_flat"]).reshape((n_src, n_lam, n_ch))
            c_neg = (mp_frame @ op["rad_neg_flat"]).reshape((n_src, n_lam, n_ch))

            n_exp = int(op["rule"].mode_counts_by_axis[ax])
            az_re = op["az_m2e_re"][ax]
            az_im = op["az_m2e_im"][ax]
            az_e2l = op["az_e2l"][ax]
            rslices = op["ring_slices"][ax]

            d_rings: list[np.ndarray] = []
            for cone_id, c_ring, is_act in (
                (c_pos_id, c_pos, has_pos),
                (c_neg_id, c_neg, has_neg),
            ):
                if not is_act:
                    d_rings.append(np.zeros((n_tgt, n_lam, n_ch), dtype=self.dtype))
                    continue
                w_re = np.empty((n_src, n_exp), dtype=self.dtype)
                w_im = np.empty((n_src, n_exp), dtype=self.dtype)
                for j, sl in enumerate(rslices):
                    if sl.start == sl.stop:
                        continue
                    w_re[:, sl] = c_ring[:, j, ch_re] @ az_re[sl, :].T
                    w_im[:, sl] = c_ring[:, j, ch_im] @ az_im[sl, :].T

                v_re, v_im = self._run_e2e_host(
                    w_re,
                    w_im,
                    op["phi_re"][cone_id],
                    op["phi_im"][cone_id],
                    cone_csrs[cone_id],
                    n_tgt,
                )

                d_ring = np.zeros((n_tgt, n_lam, n_ch), dtype=self.dtype)
                re_mask = ch_is_imag == 0
                im_mask = ~re_mask
                for j, sl in enumerate(rslices):
                    if sl.start == sl.stop:
                        continue
                    d_ring[:, j, re_mask] = v_re[:, sl] @ az_e2l[sl, :][:, re_mask]
                    d_ring[:, j, im_mask] = v_im[:, sl] @ az_e2l[sl, :][:, im_mask]
                d_rings.append(d_ring)

            d_pos, d_neg = d_rings
            # Radial E2L: (n_tgt, n_sh)
            comb = (
                d_pos[:, :, sh_to_ch]
                + sh_z_par[None, None, :] * d_neg[:, :, sh_to_ch]
            )
            loc_ax = inv_b * np.einsum(
                "bjs,sj->bs", comb, rad_e2l_val, optimize=True
            )
            if ax == 0:
                loc_tgt += loc_ax
            elif ax == 1:
                loc_tgt += loc_ax @ op["w_y2z"].T
            else:
                loc_tgt += loc_ax @ op["w_x2z"].T

    def _apply_taylor_m2l_brick(
        self,
        mp_src: np.ndarray,
        cone_csrs: tuple[_ConeCSRChunk, ...],
        loc_tgt: np.ndarray,
        level: int,
    ) -> None:
        """Exact 2d-cone ``T2E -> E2E -> E2T`` matching ``TaylorM2L``."""
        op = self._get_taylor_m2l_host_ops(level)
        n_src = int(mp_src.shape[0])
        n_tgt = int(loc_tgt.shape[0])
        n_gamma = op["n_gamma"]
        n_rad = op["n_rad"]
        n_m = op["n_m"]
        n_ch_p = op["n_ch_p"]
        n_lam = op["n_lam"]
        lam_jsm = op["lam_jsm"]  # (n_lam, n_rad, n_m)
        lam_js_ch = op["lam_js_ch"]  # (n_lam, n_rad, 2*n_m)
        s_r = op["s_r"]  # (n_lam,)
        ev_ch = op["ev_ch"]
        od_ch = op["od_ch"]
        ev_m = op["ev_m"]
        od_m = op["od_m"]
        g_scale = op["global_scale"]

        for ax in range(self.dim):
            c_pos_id = 2 * ax
            c_neg_id = 2 * ax + 1
            has_pos = cone_csrs[c_pos_id].n_pairs > 0
            has_neg = cone_csrs[c_neg_id].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            w_fwd = op["w_swaps"][ax]
            mp_frame = mp_src if w_fwd is None else (mp_src @ w_fwd.T)

            # Cartesian -> Fourier degree-block transform
            f_buf = (mp_frame @ op["c2f_t"]).reshape((n_src, n_gamma, n_rad, n_ch_p))
            # Radial Horner contraction with valid (m + 2*r <= p) power table
            g0 = np.einsum(
                "brc,jrc->bjc", f_buf[:, 0, :, :], lam_js_ch, optimize=True
            )
            g1 = np.einsum(
                "brc,jrc->bjc", f_buf[:, 1, :, :], lam_js_ch, optimize=True
            )
            c_pos = g0 + s_r[None, :, None] * g1
            c_neg = g0 - s_r[None, :, None] * g1

            n_exp = int(op["ops"].rule.mode_counts_by_axis[ax])
            az_t2e_re = op["az_t2e_re"][ax]
            az_t2e_im = op["az_t2e_im"][ax]
            az_e2t_re = op["az_e2t_re"][ax]
            az_e2t_im = op["az_e2t_im"][ax]
            rslices = op["ring_slices"][ax]

            d_rings: list[np.ndarray] = []
            for cone_id, c_ring, is_act in (
                (c_pos_id, c_pos, has_pos),
                (c_neg_id, c_neg, has_neg),
            ):
                if not is_act:
                    d_rings.append(
                        np.zeros((n_tgt, 2, n_lam, n_m), dtype=self.dtype)
                    )
                    continue
                w_re = np.zeros((n_src, n_exp), dtype=self.dtype)
                w_im = np.zeros((n_src, n_exp), dtype=self.dtype)
                for j, sl in enumerate(rslices):
                    if sl.start == sl.stop:
                        continue
                    w_re[:, sl] = c_ring[:, j, ev_ch] @ az_t2e_re[sl, :].T
                    if od_ch.size > 0:
                        w_im[:, sl] = c_ring[:, j, od_ch] @ az_t2e_im[sl, :].T

                v_re, v_im = self._run_e2e_host(
                    w_re,
                    w_im,
                    op["phi_re"][cone_id],
                    op["phi_im"][cone_id],
                    cone_csrs[cone_id],
                    n_tgt,
                )

                d_ring = np.zeros((n_tgt, 2, n_lam, n_m), dtype=self.dtype)
                for j, sl in enumerate(rslices):
                    if sl.start == sl.stop:
                        continue
                    # Even m uses v_re; odd m uses v_im
                    d_ring[:, 0, j, ev_m] = v_re[:, sl] @ az_e2t_re[sl, :][:, ev_m]
                    d_ring[:, 1, j, ev_m] = v_re[:, sl] @ az_e2t_im[sl, :][:, ev_m]
                    if od_m.size > 0:
                        d_ring[:, 0, j, od_m] = (
                            v_im[:, sl] @ az_e2t_re[sl, :][:, od_m]
                        )
                        d_ring[:, 1, j, od_m] = (
                            v_im[:, sl] @ az_e2t_im[sl, :][:, od_m]
                        )
                d_rings.append(d_ring)

            d_pos, d_neg = d_rings
            # E2T radial contraction matching taylor_e2t_radial_horner_kernel:
            # gamma=0 -> +(d_pos + d_neg), gamma=1 -> s_r * (d_neg - d_pos)
            sum_d = d_pos + d_neg
            diff_d = (d_neg - d_pos) * s_r[None, None, :, None]
            f_loc = np.empty((n_tgt, n_gamma, n_rad, 2, n_m), dtype=self.dtype)
            f_loc[:, 0, :, :, :] = np.einsum(
                "bcjm,jrm->brcm", sum_d, lam_jsm, optimize=True
            )
            f_loc[:, 1, :, :, :] = np.einsum(
                "bcjm,jrm->brcm", diff_d, lam_jsm, optimize=True
            )
            loc_ax = g_scale * (f_loc.reshape((n_tgt, op["n_f"])) @ op["f2c_t"])
            w_inv = op["w_inv_swaps"][ax]
            if w_inv is None:
                loc_tgt += loc_ax
            else:
                loc_tgt += loc_ax @ w_inv.T

        if abs(op["monopole_const"]) > 0.0:
            const_sc = float(
                g_scale * op["monopole_const"] * (op["monopole_b_norm"] ** 2)
            )
            mp0 = mp_src[:, 0]
            for csr_c in cone_csrs:
                if csr_c.n_pairs == 0:
                    continue
                t_ids = np.repeat(
                    np.arange(n_tgt, dtype=np.int32), np.diff(csr_c.starts)
                )
                np.add.at(loc_tgt[:, 0], t_ids, const_sc * mp0[csr_c.sbox])
