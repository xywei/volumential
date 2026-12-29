# SPDX-License-Identifier: MIT
"""High-throughput batched separable Sum-of-Gaussians List-1 engine."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.fast_volume_pareto._list1_loopty import (
    _apply_laplacian_loopty_impl,
    _apply_sparse_loopty_impl,
    _get_loopty_sog_groups_impl,
)
from volumential.fmm.fast_volume_pareto._sog_tables import (
    _build_1d_gauss_mats_fast,
    _build_cached_packed_sog_group,
)
from volumential.fmm.fast_volume_pareto.topology import (
    SparseSweepTopology,
    build_uniform_sweep_topology,
)
from volumential.fmm.fast_volume_pareto.types import (
    _MAX_C_Q,
    CROSS_LEVEL_SHIFTS_POS,
    FastSOGList1Timing,
    ParetoBackend,
    ParetoKernelKind,
    pareto_native_c_available,
)
from volumential.fmm.list1_sog_table import (
    SOGFlopReport,
    SOGKernelExpansion,
    SOGMemoryReport,
    _centrosymmetric_parity_blocks,
    _gl_second_derivative_1d,
    _pack_term_group,
    _PackedTermGroup,
)


class FastSOGList1Engine:
    """High-throughput batched C99+OpenMP+AVX2+FMA separable SOG List-1 engine.

    Supports arbitrary high Gauss--Legendre orders ``q = 4, 6, 8, 10, 12, 16``
    (any ``q >= 2``) for 3D Laplace and Yukawa kernels with ``< 30 ms`` setup
    and KB-scale 1D factor storage, operating on both uniform 3D box grids and
    sparse adaptive octree levels as well as cross-level ``Delta ell = +/-1``
    adaptive pairs.
    """

    def __init__(
        self,
        quad_order: int,
        *,
        kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0,
        box_extent: float = 1.0,
        tol: float = 1.0e-10,
        compress_offbox_svd: bool = True,
        cross_level: bool = False,
        custom_expansion: SOGKernelExpansion | None = None,
    ) -> None:
        t0 = time.perf_counter()
        q = int(quad_order)
        if isinstance(quad_order, bool) or q < 2:
            raise ValueError(
                f"quad_order must be an integer >= 2, got {quad_order!r}"
            )
        kind = str(kernel).lower().strip()
        if kind not in ("laplace", "yukawa"):
            raise ValueError(
                f"FastSOGList1Engine supports 'laplace' or 'yukawa', got {kernel!r}"
            )
        kap = float(kappa)
        if kind == "laplace" and kap != 0.0:
            raise ValueError(f"laplace kernel requires kappa=0.0, got {kappa!r}")
        if kind == "yukawa" and (not math.isfinite(kap) or kap <= 0.0):
            raise ValueError(f"yukawa kernel requires kappa > 0, got {kappa!r}")
        h = float(box_extent)
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError(f"box_extent must be positive, got {box_extent!r}")
        tol_f = float(tol)
        if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {tol!r}")

        self.quad_order: int = q
        self.n_q: int = q**3
        self.kernel: ParetoKernelKind = "laplace" if kind == "laplace" else "yukawa"
        self.kappa: float = kap
        self.box_extent: float = h
        self.tol: float = tol_f
        self.compress_offbox_svd: bool = bool(compress_offbox_svd)

        if custom_expansion is not None:
            unit_exp = custom_expansion
            mats_same = _build_1d_gauss_mats_fast(
                q, unit_exp.real_alphas, (0.0, 1.0), 1.0, 1.0
            )
            unit_grp = _pack_term_group(
                q,
                unit_exp.real_weights,
                mats_same[0],
                mats_same[1],
                svd_tol=0.001 * tol_f,
                compress_offbox_svd=self.compress_offbox_svd,
            )
            d2 = _gl_second_derivative_1d(q)
            self._d2_e, self._d2_o = _centrosymmetric_parity_blocks(d2)
        else:
            param_unit = round(kap * h, 12) if self.kernel == "yukawa" else 0.0
            unit_exp, unit_grp, self._d2_e, self._d2_o = (
                _build_cached_packed_sog_group(
                    self.kernel,
                    param_unit,
                    q,
                    tol_f,
                    self.compress_offbox_svd,
                    bool(cross_level),
                )
            )
        self.unit_expansion: SOGKernelExpansion = unit_exp
        h2 = h * h
        self.expansion: SOGKernelExpansion = SOGKernelExpansion(
            real_weights=np.ascontiguousarray(
                h2 * unit_exp.real_weights, dtype=np.float64
            ),
            real_alphas=unit_exp.real_alphas,
            complex_weights=unit_exp.complex_weights,
            complex_alphas=unit_exp.complex_alphas,
            tail_moments=(
                h2 * unit_exp.tail_moments[0],
                h2 * unit_exp.tail_moments[1],
                h2 * unit_exp.tail_moments[2],
            ),
            h_s=unit_exp.h_s,
            t_max=unit_exp.t_max,
        )
        self._group: _PackedTermGroup = (
            unit_grp
            if h2 == 1.0
            else _PackedTermGroup(
                is_complex=unit_grp.is_complex,
                q=unit_grp.q,
                q_ev=unit_grp.q_ev,
                q_od=unit_grp.q_od,
                n_terms=unit_grp.n_terms,
                weights=np.ascontiguousarray(
                    h2 * unit_grp.weights, dtype=np.float64
                ),
                e_blocks=unit_grp.e_blocks,
                o_blocks=unit_grp.o_blocks,
                off_mode=unit_grp.off_mode,
                off_rank=unit_grp.off_rank,
                off_u_pos=unit_grp.off_u_pos,
                off_v_pos=unit_grp.off_v_pos,
                off_d_pos=unit_grp.off_d_pos,
                u_flat=unit_grp.u_flat,
                v_flat=unit_grp.v_flat,
                d_flat=unit_grp.d_flat,
            )
        )

        # Optional cross-level 1D tables (c2f and f2c) built lazily or upfront
        self._cross_c2f_mats: np.ndarray | None = None
        self._cross_c2f_act: np.ndarray | None = None
        self._cross_f2c_mats: np.ndarray | None = None
        self._cross_f2c_act: np.ndarray | None = None
        self._loopty_sog_groups: dict[str, Any] | None = None
        self._sog_ws_cache: dict[
            tuple[int, int, int],
            tuple[np.ndarray, np.ndarray],
        ] = {}
        if cross_level:
            self._ensure_cross_level_tables()

        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: FastSOGList1Timing | None = None

    def _ensure_cross_level_tables(self) -> None:
        """Build 1D cross-level Gaussian tables ``(6, M, q, q)`` for c2f and f2c."""
        if self._cross_c2f_mats is not None:
            return
        q = self.quad_order
        alphas = self.unit_expansion.real_alphas
        n_m = int(alphas.size)
        # Positive shifts (+0.25, +0.75, +1.25); negative shifts by exact reversal!
        c2f_pos = _build_1d_gauss_mats_fast(
            q, alphas, CROSS_LEVEL_SHIFTS_POS, 0.5, 1.0
        )  # (3, M, q, q)
        f2c_pos = _build_1d_gauss_mats_fast(
            q, alphas, CROSS_LEVEL_SHIFTS_POS, 1.0, 0.5
        )  # (3, M, q, q)

        def _mirror_6(pos_mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            full = np.empty((6, n_m, q, q), dtype=np.float64)
            # Indices: 0:-1.25, 1:-0.75, 2:-0.25, 3:+0.25, 4:+0.75, 5:+1.25
            full[3] = pos_mats[0]
            full[4] = pos_mats[1]
            full[5] = pos_mats[2]
            full[2] = pos_mats[0, :, ::-1, ::-1]
            full[1] = pos_mats[1, :, ::-1, ::-1]
            full[0] = pos_mats[2, :, ::-1, ::-1]
            max_abs = np.max(np.abs(full), axis=(2, 3))  # (6, M)
            ref_m = np.maximum(np.max(max_abs, axis=0), 1.0e-30)
            act = (max_abs > (1.0e-3 * self.tol) * ref_m[None, :]).astype(np.uint8)
            return np.ascontiguousarray(full), np.ascontiguousarray(act)

        self._cross_c2f_mats, self._cross_c2f_act = _mirror_6(c2f_pos)
        self._cross_f2c_mats, self._cross_f2c_act = _mirror_6(f2c_pos)

    @property
    def n_terms(self) -> int:
        """Total number of real Gaussian terms in this engine."""
        return self._group.n_terms

    def memory_report(self) -> SOGMemoryReport:
        """Return exact storage metrics for this SOG engine vs dense tables."""
        dense_one = self.n_q * self.n_q * 8
        tail_bytes = int(self._d2_e.nbytes + self._d2_o.nbytes) + 24
        alpha_bytes = int(self.expansion.real_alphas.nbytes)
        cross_bytes = 0
        if self._cross_c2f_mats is not None and self._cross_f2c_mats is not None:
            cross_bytes = int(
                self._cross_c2f_mats.nbytes + self._cross_f2c_mats.nbytes
            )
        total_bytes = self._group.nbytes + alpha_bytes + tail_bytes + cross_bytes
        return SOGMemoryReport(
            quad_order=self.quad_order,
            n_q=self.n_q,
            n_terms=self.n_terms,
            n_real_terms=self.n_terms,
            n_complex_terms=0,
            n_coupled_terms=self._group.n_coupled,
            n_self_only_terms=self._group.n_self_only,
            sog_real_scalars=total_bytes // 8,
            sog_storage_scalars=total_bytes // 8,
            sog_total_bytes=total_bytes,
            dense_26_neighbors_bytes=26 * dense_one,
            dense_all_27_bytes=27 * dense_one,
            total_compression_ratio=(27 * dense_one) / max(total_bytes, 1),
        )

    def flop_report(self) -> SOGFlopReport:
        """Return exact counted real FLOPs per box for 3-stage separable apply."""
        q = self.quad_order
        q2 = q * q
        q3 = q2 * q
        q_ev = (q + 1) // 2
        q_od = q // 2
        parity_fma = q_ev * q_ev + q_od * q_od
        parity_add = 4 * q_od
        acc = 0
        grp = self._group
        for m in range(grp.n_terms):
            axis_fma = q2 * parity_fma
            mode = int(grp.off_mode[m])
            if mode == 1:
                r = int(grp.off_rank[m])
                axis_fma += 2 * q2 * (2 * r * q)
            elif mode == 2:
                axis_fma += 2 * q2 * q2
            acc += (3 * axis_fma + q3) * 2 + (3 * q2 * parity_add)

        c0, c1, c2 = self.expansion.tail_moments
        tail_fma = 0
        tail_add = 0
        if c0 != 0.0:
            tail_fma += q3
        if c1 != 0.0 or c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        if c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        tail_flops = 2 * tail_fma + tail_add
        total_flops = acc + tail_flops
        dense_27 = 27 * q3 * q3 * 2
        return SOGFlopReport(
            quad_order=q,
            n_terms=self.n_terms,
            n_coupled_terms=grp.n_coupled,
            n_self_only_terms=grp.n_self_only,
            real_flops_per_box=acc,
            tail_flops_per_box=tail_flops,
            total_flops_per_box=total_flops,
            dense_27_flops_per_box=dense_27,
            flops_speedup_vs_dense=dense_27 / max(total_flops, 1),
        )

    def _apply_1d_axis_last_numpy(
        self, m: int, delta_axis: int, arr: np.ndarray
    ) -> np.ndarray | None:
        """Apply mode *m* along the last axis in pure NumPy."""
        grp = self._group
        q = self.quad_order
        if delta_axis == 0:
            q_half = q // 2
            e_blk = grp.e_blocks[m]
            o_blk = grp.o_blocks[m]
            out = np.empty_like(arr)
            lo = arr[..., :q_half]
            hi = arr[..., q - 1 : q - 1 - q_half : -1]
            ve_head = lo + hi
            vo = lo - hi
            ve = (
                np.concatenate([ve_head, arr[..., q_half : q_half + 1]], axis=-1)
                if (q & 1)
                else ve_head
            )
            ye = ve @ e_blk.T
            yo = vo @ o_blk.T
            out[..., :q_half] = ye[..., :q_half] + yo
            out[..., q - 1 : q - 1 - q_half : -1] = ye[..., :q_half] - yo
            if q & 1:
                out[..., q_half] = ye[..., q_half]
            return out

        mode = int(grp.off_mode[m])
        if mode == 0:
            return None
        if mode == 1:
            r = int(grp.off_rank[m])
            u_pos = int(grp.off_u_pos[m])
            v_pos = int(grp.off_v_pos[m])
            u_m = grp.u_flat[u_pos : u_pos + q * r].reshape(q, r)
            v_m = grp.v_flat[v_pos : v_pos + r * q].reshape(r, q)
            if delta_axis > 0:
                return (arr @ v_m.T) @ u_m.T
            return (arr[..., ::-1] @ v_m.T) @ u_m[::-1, :].T

        d_pos = int(grp.off_d_pos[m])
        gp = grp.d_flat[d_pos : d_pos + q * q].reshape(q, q)
        if delta_axis > 0:
            return arr @ gp.T
        return arr @ gp[::-1, ::-1].T

    def _apply_laplacian_numpy(self, f_boxes: np.ndarray) -> np.ndarray:
        """Apply exact 3D box Laplacian via parity-folded ``D2`` in NumPy."""
        q = self.quad_order
        q_half = q // 2

        def _d2_last(a: np.ndarray) -> np.ndarray:
            out = np.empty_like(a)
            lo = a[..., :q_half]
            hi = a[..., q - 1 : q - 1 - q_half : -1]
            ve_h = lo + hi
            vo = lo - hi
            ve = (
                np.concatenate([ve_h, a[..., q_half : q_half + 1]], axis=-1)
                if (q & 1)
                else ve_h
            )
            ye = ve @ self._d2_e.T
            yo = vo @ self._d2_o.T
            out[..., :q_half] = ye[..., :q_half] + yo
            out[..., q - 1 : q - 1 - q_half : -1] = ye[..., :q_half] - yo
            if q & 1:
                out[..., q_half] = ye[..., q_half]
            return out

        f3 = f_boxes.reshape(-1, q, q, q)
        lz = _d2_last(f3)
        ly = np.swapaxes(_d2_last(np.swapaxes(f3, -2, -1)), -2, -1)
        lx = np.swapaxes(_d2_last(np.swapaxes(f3, -3, -1)), -3, -1)
        return (lx + ly + lz).reshape(f_boxes.shape)

    def _apply_sparse_numpy(
        self,
        topology: SparseSweepTopology,
        f_s0: np.ndarray,
        out_s0: np.ndarray,
        *,
        out_scale: float = 1.0,
    ) -> None:
        """Pure-NumPy exact reference for sparse 3-stage separable SOG sweep."""
        q = self.quad_order
        n0, n1, n2 = topology.n_s0, topology.n_s1, topology.n_s2
        if n0 == 0:
            return
        f4 = f_s0.reshape(n0, q, q, q)
        acc = np.zeros((n0, q, q, q), dtype=np.float64)

        c0, c1, c2 = self.expansion.tail_moments
        if c0 != 0.0:
            acc += c0 * f4
        if c1 != 0.0 or c2 != 0.0:
            lap1 = self._apply_laplacian_numpy(f_s0).reshape(n0, q, q, q)
            if c1 != 0.0:
                acc += c1 * lap1
            if c2 != 0.0:
                acc += c2 * self._apply_laplacian_numpy(
                    lap1.reshape(n0, self.n_q)
                ).reshape(n0, q, q, q)

        grp = self._group
        for m in range(grp.n_terms):
            wm = float(grp.weights[m])
            if int(grp.off_mode[m]) == 0:
                t1 = self._apply_1d_axis_last_numpy(
                    m, 0, np.transpose(f4, (0, 2, 3, 1))
                )
                assert t1 is not None
                t2 = self._apply_1d_axis_last_numpy(
                    m, 0, np.transpose(t1, (0, 2, 3, 1))
                )
                assert t2 is not None
                t3 = self._apply_1d_axis_last_numpy(
                    m, 0, np.transpose(t2, (0, 2, 3, 1))
                )
                assert t3 is not None
                acc += wm * t3
                continue

            # Coupled 3-stage sweep
            def _stage(
                nbr: np.ndarray,
                n_dst: int,
                src: np.ndarray,
                term_idx: int,
            ) -> np.ndarray:
                # src has shape (n_src, q, q, q) with sweep axis at axis 1
                src_last = np.transpose(src, (0, 2, 3, 1))
                y_out = np.zeros((n_dst, q, q, q), dtype=np.float64)
                for col, d_ax in ((1, 0), (0, +1), (2, -1)):
                    mask = nbr[:, col] >= 0
                    if not np.any(mask):
                        continue
                    sub = self._apply_1d_axis_last_numpy(
                        term_idx, d_ax, src_last[nbr[mask, col]]
                    )
                    if sub is not None:
                        y_out[mask] += sub
                return y_out

            t1 = _stage(topology.x_nbr, n1, f4, m)
            t2 = _stage(topology.y_nbr, n2, t1, m)
            t3 = _stage(topology.z_nbr, n0, t2, m)
            acc += wm * t3

        out_s0 += out_scale * acc.reshape(n0, self.n_q)

    def _get_loopty_sog_groups(self) -> dict[str, Any]:
        """Pack SOG terms once into contiguous self, dense, and per-rank groups."""
        return _get_loopty_sog_groups_impl(self)

    def _apply_laplacian_loopty(self, f_boxes: np.ndarray) -> np.ndarray:
        """Apply exact 3D box Laplacian via Loopty parity-folded ``D2``."""
        return _apply_laplacian_loopty_impl(self, f_boxes)

    def _apply_sparse_loopty(
        self,
        topology: SparseSweepTopology,
        f_s0: np.ndarray,
        out_s0: np.ndarray,
        *,
        out_scale: float = 1.0,
    ) -> None:
        """Execute 3-stage separable SOG List-1 sweep via Loopty Native-C kernels."""
        return _apply_sparse_loopty_impl(
            self,
            topology,
            f_s0,
            out_s0,
            out_scale=out_scale,
        )

    def apply_sparse_level(
        self,
        topology: SparseSweepTopology,
        f_s0: np.ndarray,
        *,
        out_s0: np.ndarray | None = None,
        out_scale: float = 1.0,
        backend: ParetoBackend = "auto",
    ) -> np.ndarray:
        """Apply List-1 SOG operator on an arbitrary sparse same-level box set.

        :arg topology: Precomputed :class:`SparseSweepTopology` for the level.
        :arg f_s0: Source nodal densities of shape ``(n_s0, q^3)``.
        :arg out_s0: Optional output buffer ``(n_s0, q^3)`` accumulated in-place.
        :arg out_scale: Multiplicative scale factor applied to the result (e.g.
            ``(h_level / box_extent)**2`` for Laplace level reuse).
        :arg backend: ``"auto"``, ``"c"``, or ``"numpy"``.
        :returns: Target potentials of shape ``(n_s0, q^3)``.
        """
        f_c = np.ascontiguousarray(f_s0, dtype=np.float64)
        if f_c.shape != (topology.n_s0, self.n_q):
            raise ValueError(
                f"Expected f_s0 shape {(topology.n_s0, self.n_q)}, got {f_c.shape}"
            )
        if out_s0 is None:
            out_arr = np.zeros((topology.n_s0, self.n_q), dtype=np.float64)
        else:
            out_arr = out_s0
            if out_arr.shape != (topology.n_s0, self.n_q):
                raise ValueError(
                    f"Expected out_s0 shape {(topology.n_s0, self.n_q)}, "
                    f"got {out_arr.shape}"
                )
        if topology.n_s0 == 0:
            return out_arr

        use_native = (
            backend in ("auto", "c")
            and self.quad_order <= _MAX_C_Q
            and pareto_native_c_available()
        )
        if backend == "c" and not use_native:
            raise RuntimeError(
                "Compiled Loopty Pareto backend requested but unavailable"
            )

        t0 = time.perf_counter()
        if use_native:
            self._apply_sparse_loopty(
                topology, f_c, out_arr, out_scale=out_scale
            )
            used = "c"
        else:
            self._apply_sparse_numpy(topology, f_c, out_arr, out_scale=out_scale)
            used = "numpy"
        dt = time.perf_counter() - t0
        flops = self.flop_report().total_flops_per_box * topology.n_s0
        self.last_timing = FastSOGList1Timing(
            setup_s=self.setup_time_s,
            apply_s=dt,
            total_flops=flops,
            attained_gflops=(flops / max(dt, 1.0e-12)) * 1.0e-9,
            backend_used=used,
        )
        return out_arr

    def apply_grid(
        self,
        f_grid: np.ndarray,
        *,
        periodic: bool = False,
        backend: ParetoBackend = "auto",
    ) -> np.ndarray:
        """Apply the 27-box List-1 operator on a uniform ``(nx, ny, nz, q^3)`` grid.

        :arg f_grid: Nodal densities of shape ``(nx, ny, nz, q^3)``.
        :arg periodic: If ``True``, wrap boundary boxes periodically.
        :arg backend: ``"auto"``, ``"c"``, or ``"numpy"``.
        :returns: Target potentials of shape ``(nx, ny, nz, q^3)``.
        """
        arr = np.ascontiguousarray(f_grid, dtype=np.float64)
        if arr.ndim != 4 or arr.shape[3] != self.n_q:
            raise ValueError(
                f"Expected f_grid shape (nx, ny, nz, {self.n_q}), got {arr.shape}"
            )
        nx, ny, nz, _ = arr.shape
        topo = build_uniform_sweep_topology(nx, ny, nz, periodic=periodic)
        out = self.apply_sparse_level(
            topo, arr.reshape(nx * ny * nz, self.n_q), backend=backend
        )
        return out.reshape(nx, ny, nz, self.n_q)

    def apply_cross_level(
        self,
        direction: Literal["c2f", "f2c"],
        tgt_leaf_ids: np.ndarray,
        group_starts: np.ndarray,
        pair_src_leaf: np.ndarray,
        pair_sx: np.ndarray,
        pair_sy: np.ndarray,
        pair_sz: np.ndarray,
        pair_scale: np.ndarray,
        f_leaves: np.ndarray,
        out_leaves: np.ndarray,
        *,
        backend: ParetoBackend = "auto",
    ) -> None:
        """Accumulate cross-level ``Delta ell = +/-1`` 1D separable SOG interactions.

        Uses zero stored 3D matrices — only the six ``q x q`` 1D shift tables
        for shifts ``(-1.25, -0.75, -0.25, +0.25, +0.75, +1.25)`` in coarser-box
        units.
        """
        n_grp = int(tgt_leaf_ids.size)
        if n_grp == 0 or self.n_terms == 0:
            return
        self._ensure_cross_level_tables()
        mats = self._cross_c2f_mats if direction == "c2f" else self._cross_f2c_mats
        act = self._cross_c2f_act if direction == "c2f" else self._cross_f2c_act
        assert mats is not None and act is not None

        use_native = (
            backend in ("auto", "c")
            and self.quad_order <= _MAX_C_Q
            and pareto_native_c_available()
        )
        if use_native:
            from loopty import Rows

            from volumential.fmm._pareto_kernels import native_c_pareto_kernel

            q = self.quad_order
            n_lv = int(f_leaves.shape[0])
            kern = native_c_pareto_kernel(
                "sog_cross_level", "<f8", parallel=True
            )
            kern(
                np.ascontiguousarray(tgt_leaf_ids, dtype=np.int32),
                Rows(
                    np.ascontiguousarray(pair_src_leaf, dtype=np.int32),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                Rows(
                    np.ascontiguousarray(pair_sx, dtype=np.int32),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                Rows(
                    np.ascontiguousarray(pair_sy, dtype=np.int32),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                Rows(
                    np.ascontiguousarray(pair_sz, dtype=np.int32),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                Rows(
                    np.ascontiguousarray(pair_scale, dtype=np.float64),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                self.unit_expansion.real_weights,
                mats,
                act,
                f_leaves.reshape(n_lv, q, q, q),
                out_leaves.reshape(n_lv, q, q, q),
            )
            return

        # Pure-NumPy fallback
        q = self.quad_order
        w_unit = self.unit_expansion.real_weights
        for g in range(n_grp):
            tl = int(tgt_leaf_ids[g])
            ob = out_leaves[tl].reshape(q, q, q)
            for ip in range(int(group_starts[g]), int(group_starts[g + 1])):
                sl = int(pair_src_leaf[ip])
                sx, sy, sz = int(pair_sx[ip]), int(pair_sy[ip]), int(pair_sz[ip])
                sc = float(pair_scale[ip])
                fb = f_leaves[sl].reshape(q, q, q)
                for m in range(self.n_terms):
                    if not (act[sx, m] and act[sy, m] and act[sz, m]):
                        continue
                    t1 = np.einsum("ij,jkl->ikl", mats[sx, m], fb)
                    t2 = np.einsum("ij,kjl->kil", mats[sy, m], t1)
                    t3 = np.einsum("ij,klj->kli", mats[sz, m], t2)
                    ob += (sc * float(w_unit[m])) * t3
