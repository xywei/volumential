# SPDX-License-Identifier: MIT
"""Separable Sum-of-Gaussians (SOG) 2D/3D List 1 near-field boxcode tables."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from volumential.fmm.list1_sog_table._expansion import (
    _MAX_C_Q as _MAX_C_Q,
    ALL_NONSELF_OFFSETS_3D as ALL_NONSELF_OFFSETS_3D,
    CANONICAL_NONSELF_OFFSETS_3D as CANONICAL_NONSELF_OFFSETS_3D,
    MAX_HELMHOLTZ_KH as MAX_HELMHOLTZ_KH,
    ApplyBackend as ApplyBackend,
    KernelKind as KernelKind,
    List1SOGConfig,
    SOGFlopReport,
    SOGKernelExpansion,
    SOGMemoryReport,
    _add_laplacian_tail_numpy as _add_laplacian_tail_numpy,
    _apply_laplacian_nd_numpy as _apply_laplacian_nd_numpy,
    _apply_parity_1d_last as _apply_parity_1d_last,
    _build_1d_gaussian_matrices as _build_1d_gaussian_matrices,
    _cached_unit_laplace_packed_group as _cached_unit_laplace_packed_group,
    _centrosymmetric_parity_blocks as _centrosymmetric_parity_blocks,
    _compute_sog_flop_report as _compute_sog_flop_report,
    _compute_sog_memory_report as _compute_sog_memory_report,
    _gl_first_derivative_1d as _gl_first_derivative_1d,
    _gl_second_derivative_1d as _gl_second_derivative_1d,
    _hsvd_exponential_fit as _hsvd_exponential_fit,
    _pack_term_group as _pack_term_group,
    _PackedTermGroup as _PackedTermGroup,
    _reweight_packed_group as _reweight_packed_group,
    _unit_laplace_sog_grid as _unit_laplace_sog_grid,
    _validate_kernel_and_param as _validate_kernel_and_param,
    build_1d_gaussian_mats as build_1d_gaussian_mats,
    build_dmk_local_sog_expansion as build_dmk_local_sog_expansion,
    build_sog_kernel_expansion,
    compute_heat_tail_gammas as compute_heat_tail_gammas,
    sog_native_c_available,
)


def _apply_offbox_1d_last(
    grp: _PackedTermGroup, m: int, delta_1d: int, arr: np.ndarray
) -> np.ndarray:
    """Apply 1D off-box factor ``delta_1d in (-1, +1)`` along the last axis."""
    q = grp.q
    if int(grp.off_mode[m]) == 1:
        r, u0, v0 = (
            int(grp.off_rank[m]), int(grp.off_u_pos[m]), int(grp.off_v_pos[m])
        )
        um = grp.u_flat[u0 : u0 + q * r].reshape(q, r)
        vm = grp.v_flat[v0 : v0 + r * q].reshape(r, q)
        if delta_1d == 1:
            return (arr @ vm.T) @ um.T
        return ((arr[..., ::-1] @ vm.T) @ um.T)[..., ::-1]
    d0 = int(grp.off_d_pos[m])
    gp = grp.d_flat[d0 : d0 + q * q].reshape(q, q)
    return arr @ gp.T if delta_1d == 1 else (arr[..., ::-1] @ gp.T)[..., ::-1]


def _apply_group_sparse_numpy(
    dim: int, q: int, grp: _PackedTermGroup, topology: Any,
    f_nd: np.ndarray, acc: np.ndarray,
) -> None:
    """Pure-NumPy 2D/3D separable sweep for one packed term group."""
    if grp.n_terms == 0:
        return
    perm = (0, 2, 1) if dim == 2 else (0, 2, 3, 1)
    stages = (
        ((topology.x_nbr, topology.n_s1), (topology.y_nbr, topology.n_s0))
        if dim == 2 else (
            (topology.x_nbr, topology.n_s1),
            (topology.y_nbr, topology.n_s2),
            (topology.z_nbr, topology.n_s0),
        )
    )
    for m in range(grp.n_terms):
        wm = grp.weights[m]
        if wm == 0.0:
            continue
        cur = f_nd
        if int(grp.off_mode[m]) == 0:
            for _ in range(dim):
                cur = _apply_parity_1d_last(
                    np.transpose(cur, perm), grp.e_blocks[m], grp.o_blocks[m]
                )
        else:
            for nbr, nd in stages:
                sl = np.transpose(cur, perm)
                nxt = np.zeros((nd, *((q,) * dim)), dtype=acc.dtype)
                for col, dax in ((1, 0), (0, +1), (2, -1)):
                    msk = nbr[:, col] >= 0
                    if np.any(msk):
                        si = sl[nbr[msk, col]]
                        nxt[msk] += (
                            _apply_parity_1d_last(
                                si, grp.e_blocks[m], grp.o_blocks[m]
                            )
                            if dax == 0 else _apply_offbox_1d_last(grp, m, dax, si)
                        )
                cur = nxt
        acc += wm * cur


class List1SOGTable:
    """Separable Sum-of-Gaussians 2D/3D List 1 near-field interaction table."""

    def __init__(
        self, *, config: List1SOGConfig, dtype: np.dtype[Any],
        expansion: SOGKernelExpansion, real_group: _PackedTermGroup,
        complex_group: _PackedTermGroup, d2_e: np.ndarray, d2_o: np.ndarray,
    ) -> None:
        self.config, self.dim, self.dtype = config, int(config.dim), np.dtype(dtype)
        self.quad_order = int(config.quad_order)
        self.n_q, self.expansion = self.quad_order**self.dim, expansion
        self._real_group = self._group = real_group
        self._complex_group = complex_group
        self._loopty_sog_groups: dict[str, Any] | None = None
        self._d2_e = np.ascontiguousarray(d2_e, float)
        self._d2_o = np.ascontiguousarray(d2_o, float)

    @property
    def n_terms(self) -> int:
        """Total number of Gaussian terms (real + complex)."""
        return self._real_group.n_terms + self._complex_group.n_terms

    def apply_grid(
        self, f_grid: np.ndarray, *, periodic: bool = False,
        backend: ApplyBackend = "auto",
    ) -> np.ndarray:
        """Apply the 2D/3D List 1 operator to a uniform ``(*grid, q^d)`` grid."""
        from volumential.fmm.fast_volume_pareto.list1_engine import (
            _apply_sog_sparse_unified,
        )
        from volumential.fmm.fast_volume_pareto.topology import (
            build_uniform_sweep_topology,
        )

        arr = np.asarray(f_grid)
        if arr.ndim != self.dim + 1 or arr.shape[self.dim] != self.n_q:
            raise ValueError(f"Expected f_grid shape (*g, {self.n_q}), {arr.shape}")
        if backend not in ("auto", "c", "numpy"):
            raise ValueError(f"Invalid backend={backend!r}")
        use_c = (
            backend != "numpy" and self.quad_order <= _MAX_C_Q
            and sog_native_c_available()
        )
        if backend == "c" and not use_c:
            raise RuntimeError(f"C99 backend unavailable or q > {_MAX_C_Q}")
        gs = arr.shape[: self.dim]
        nb, dt = int(np.prod(gs)), np.result_type(arr.dtype, self.dtype)
        out = np.zeros((nb, self.n_q), dtype=dt)
        if nb > 0:
            topo = build_uniform_sweep_topology(*gs, periodic=periodic)
            _apply_sog_sparse_unified(
                self, topo, np.ascontiguousarray(arr.reshape(nb, self.n_q), dt),
                out, use_c=use_c,
            )
        return out.reshape(*gs, self.n_q)

    def apply_adaptive_tree(
        self, tree: Any, f_leaves: np.ndarray, *, backend: ApplyBackend = "auto"
    ) -> np.ndarray:
        """Evaluate same-level & cross-level List-1 on a 2:1 adaptive tree."""
        from volumential.fmm.fast_volume_pareto.list1_engine import (
            FastSOGList1Engine,
            _apply_tree_cross_group_sog,
            _apply_tree_same_level_sog,
        )

        fa = np.asarray(f_leaves)
        out = np.zeros(fa.shape, dtype=np.result_type(fa.dtype, self.dtype))
        st = tree.same_level_leaf_topologies()
        c_levs = {
            int(x) for grp in (tree.cross_list1_c2f, tree.cross_list1_f2c)
            if grp.n_pairs > 0 for x in np.unique(grp.pair_coarse_level)
        }
        engs = {
            lv: FastSOGList1Engine(
                self.quad_order, kernel=self.config.kernel, kappa=self.config.param,
                box_extent=float(tree.root_extent) * (0.5**lv), tol=self.config.tol,
                compress_offbox_svd=self.config.compress_offbox_svd,
                cross_level=(lv in c_levs), dim=self.dim,
            )
            for lv in sorted(set(st) | c_levs)
        }
        _apply_tree_same_level_sog(
            st, lambda lv: engs[lv], lambda _lv: 1.0,
            fa, out, int(fa.shape[0]), backend,
        )
        c_grps: tuple[tuple[Literal["c2f", "f2c"], Any], ...] = (
            ("c2f", tree.cross_list1_c2f), ("f2c", tree.cross_list1_f2c),
        )
        for dn, grp in c_grps:
            _apply_tree_cross_group_sog(
                dn, grp, float(tree.root_extent), None, engs, fa, out, backend
            )
        return out

    def apply_offset(
        self, delta: tuple[int, ...], f_boxes: np.ndarray
    ) -> np.ndarray:
        """Apply a single 2D/3D List 1 offset ``delta`` to ``(..., q^d)``."""
        if len(delta) != self.dim or max(abs(int(d)) for d in delta) > 1:
            raise ValueError(f"Invalid delta={delta!r} for dim={self.dim}")
        di, arr = tuple(int(d) for d in delta), np.asarray(f_boxes)
        if arr.shape[-1] != self.n_q:
            raise ValueError(f"Expected trailing {self.n_q}, got {arr.shape}")
        lead, nl = arr.shape[:-1], len(arr.shape) - 1
        dt = np.result_type(arr.dtype, self.dtype)
        f_nd = arr.reshape(*lead, *((self.quad_order,) * self.dim))
        out_nd = np.zeros_like(f_nd, dtype=dt)
        perm = (
            [*range(nl), nl + 2, nl, nl + 1]
            if self.dim == 3 else [*range(nl), nl + 1, nl]
        )
        for grp in (self._real_group, self._complex_group):
            for m in range(grp.n_terms):
                if grp.weights[m] == 0.0:
                    continue
                cur: np.ndarray | None = f_nd
                for ax in range(self.dim - 1, -1, -1):
                    sw = cur if ax == self.dim - 1 else np.swapaxes(
                        cur, ax - self.dim, -1
                    )
                    if di[ax] == 0:
                        cur = _apply_parity_1d_last(
                            sw, grp.e_blocks[m], grp.o_blocks[m]
                        )
                    elif int(grp.off_mode[m]) == 0:
                        cur = None
                        break
                    else:
                        cur = _apply_offbox_1d_last(grp, m, di[ax], sw)
                if cur is not None:
                    out_nd += grp.weights[m] * np.transpose(cur, perm)
        if all(d == 0 for d in di):
            _add_laplacian_tail_numpy(
                out_nd, f_nd, self.expansion.tail_moments,
                self._d2_e, self._d2_o, self.dim,
            )
        return np.ascontiguousarray(out_nd.reshape(*lead, self.n_q), dtype=dt)

    def apply_stencil_27(
        self, f_stencil: Mapping[tuple[int, int, int], np.ndarray] | np.ndarray,
        *, backend: ApplyBackend = "auto",
    ) -> np.ndarray:
        """Evaluate the 27-box 3D List 1 potential on the center target box."""
        if isinstance(f_stencil, Mapping):
            if not f_stencil:
                return np.zeros(self.n_q, dtype=self.dtype)
            dt = np.result_type(
                *(np.asarray(v).dtype for v in f_stencil.values()), self.dtype
            )
            arr = np.zeros((3, 3, 3, self.n_q), dtype=dt)
            for (dx, dy, dz), vec in f_stencil.items():
                if max(abs(int(dx)), abs(int(dy)), abs(int(dz))) > 1:
                    raise ValueError(f"offset out of range: {(dx, dy, dz)!r}")
                arr[1 - int(dx), 1 - int(dy), 1 - int(dz)] = np.asarray(vec)
        else:
            arr = np.asarray(f_stencil)
            if arr.shape != (3, 3, 3, self.n_q):
                raise ValueError(f"Expected f_stencil shape, got {arr.shape}")
        return self.apply_grid(arr, periodic=False, backend=backend)[1, 1, 1].copy()

    def reconstruct_block_matrix(self, delta: tuple[int, ...]) -> np.ndarray:
        """Materialize the dense ``(q^d, q^d)`` matrix for offset *delta*."""
        return np.ascontiguousarray(
            self.apply_offset(delta, np.eye(self.n_q, dtype=float)).T
        )

    def memory_report(self) -> SOGMemoryReport:
        """Return exact byte- and scalar-level storage vs dense List 1 tables."""
        return _compute_sog_memory_report(
            self.dim, self.quad_order, self.dtype, self.expansion,
            self._real_group, self._complex_group, self._d2_e, self._d2_o,
        )

    def flop_report(self, *, input_is_complex: bool = False) -> SOGFlopReport:
        """Return exact counted real FLOPs per box for ``dim``-stage apply."""
        return _compute_sog_flop_report(
            self.dim, self.quad_order, self.dtype, self.expansion.tail_moments,
            self._real_group, self._complex_group,
            input_is_complex=input_is_complex,
        )


def build_list1_sog_table(config: List1SOGConfig) -> List1SOGTable:
    """Build a separable Sum-of-Gaussians 2D/3D List 1 table from *config*."""
    kind, pv, dtype = _validate_kernel_and_param(config.kernel, config.param)
    q, dim = int(config.quad_order), int(config.dim)
    exp = build_sog_kernel_expansion(
        kind, pv, q, box_extent=config.box_extent, tol=config.tol, dim=dim
    )
    st, comp = 0.001 * float(config.tol), bool(config.compress_offbox_svd)
    if kind in ("laplace", "yukawa"):
        bg, d2e, d2o = _cached_unit_laplace_packed_group(
            dim, q, float(config.tol), comp
        )
        rg, ec = _reweight_packed_group(bg, exp.real_weights), np.zeros(
            (0, q, q), np.complex128
        )
        cg = _pack_term_group(
            q, exp.complex_weights, ec, ec, svd_tol=st, compress_offbox_svd=comp
        )
    else:
        rg, cg = (
            _pack_term_group(
                q, w, *_build_1d_gaussian_matrices(q, a),
                svd_tol=st, compress_offbox_svd=comp,
            )
            for w, a in (
                (exp.real_weights, exp.real_alphas),
                (exp.complex_weights, exp.complex_alphas),
            )
        )
        d2e, d2o = _centrosymmetric_parity_blocks(_gl_second_derivative_1d(q))
    return List1SOGTable(
        config=config, dtype=dtype, expansion=exp,
        real_group=rg, complex_group=cg, d2_e=d2e, d2_o=d2o,
    )


__all__ = [
    "ALL_NONSELF_OFFSETS_3D", "CANONICAL_NONSELF_OFFSETS_3D", "MAX_HELMHOLTZ_KH",
    "ApplyBackend", "KernelKind", "List1SOGConfig", "List1SOGTable",
    "SOGFlopReport", "SOGKernelExpansion", "SOGMemoryReport",
    "build_list1_sog_table", "build_sog_kernel_expansion", "sog_native_c_available",
]

for _nm in __all__:
    _o = globals().get(_nm)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _nm, _o
