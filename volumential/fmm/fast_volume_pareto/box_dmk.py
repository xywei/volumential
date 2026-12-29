# SPDX-License-Identifier: MIT
"""3D Dual-Space Multilevel Kernel-Splitting volume solver (Box-DMK)."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.fast_volume_pareto._dmk_kernels import (
    _run_dmk_downward_loopty_impl,
    _run_dmk_upward_loopty_impl,
    _run_pw_level_loopty_impl,
    _run_pw_level_numpy_impl,
)
from volumential.fmm.fast_volume_pareto._dmk_tables import (
    _build_dmk_1d_transfer_mats,
    _build_dmk_sym_pw_mats,
    _eval_pareto_diff_fourier_3d,
    _eval_pareto_root_fourier_3d,
    _pareto_select_dmk_plan,
    _ParetoDMKPlanSpec,
    _select_dmk_proxy_order,
)
from volumential.fmm.fast_volume_pareto._sog_tables import (
    _build_dmk_local_sog_expansion,
)
from volumential.fmm.fast_volume_pareto.list1_engine import FastSOGList1Engine
from volumential.fmm.fast_volume_pareto.octree import (
    CrossLevelPairGroup,
    VolumeOctree3D,
)
from volumential.fmm.fast_volume_pareto.topology import SparseSweepTopology
from volumential.fmm.fast_volume_pareto.types import (
    ParetoBackend,
    ParetoKernelKind,
    ParetoVolumeTiming,
    _read_vmhwm_mb,
    pareto_native_c_available,
)


class FastNativeBoxDMK:
    """Compiled C99+OpenMP+AVX2+FMA 3D Box-DMK with cached ``< 50 ms`` setup.

    Implements true Dual-Space Multilevel Kernel-Splitting (DMK) on uniform
    and 2:1-graded adaptive 3D Gauss--Legendre octrees (``q = 4..16``, Laplace
    and Yukawa) with:

    - Zero List-3 and zero List-4 interactions (exact telescoping across all
      adaptive leaf levels).
    - Streaming leaf-proxy memory management (only internal boxes allocate
      ``P^3`` proxy arrays, keeping peak RSS well below ``500 MB`` even at
      ``tol = 1e-10``).
    - Real even/odd parity-folded half-spectrum 3D plane-wave transforms
      (``8x`` fewer FLOPs than naive complex 3D DFTs).
    - 3-stage separable 1D colleague plane-wave shifts.
    - :class:`FastSOGList1Engine` for all same-level and touching cross-level
      local residual Gaussians.
    """

    def __init__(
        self,
        tree: VolumeOctree3D,
        *,
        quad_order: int,
        kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0,
        tol: float = 1.0e-9,
        backend: ParetoBackend = "auto",
    ) -> None:
        t0 = time.perf_counter()
        self.tree: VolumeOctree3D = tree
        self.quad_order: int = int(quad_order)
        self.n_q: int = self.quad_order**3
        self.kernel: ParetoKernelKind = kernel
        self.kappa: float = float(kappa)
        self.tol: float = float(tol)
        self.backend: ParetoBackend = backend
        self.n_leaves: int = tree.n_leaves
        self.n_dof: int = self.n_leaves * self.n_q

        # Build DMK multilevel splitting schedule
        # Difference levels run 0 .. tree.max_level - 1 (n_diff = tree.max_level).
        # _pareto_select_dmk_plan applies a ~10x conservative safety margin;
        # calibrating eps_split = min(0.05, 10.0 * tol) keeps >= 5x margin
        # while trimming proxy_order and n_pw to the true Pareto frontier.
        if self.kernel == "yukawa" and (
            not math.isfinite(self.kappa) or self.kappa <= 0.0
        ):
            raise ValueError(
                f"Yukawa kernel requires finite kappa > 0, got {kappa!r}"
            )
        n_diff = max(0, tree.max_level)
        eps_split = min(0.05, 10.0 * self.tol)
        self.plan: _ParetoDMKPlanSpec = _pareto_select_dmk_plan(
            tree.root_extent, n_diff, eps=eps_split
        )

        # Select minimal even kernel-weighted proxy order P (14..50 for 1e-3..1e-10)
        p_root = _select_dmk_proxy_order(
            self.plan.root_level.k_max * self.plan.root_level.box_extent,
            self.plan.root_level.sigma_fine / self.plan.root_level.box_extent,
            self.tol,
        )
        if self.plan.diff_levels:
            d0 = self.plan.diff_levels[0]
            p_diff = _select_dmk_proxy_order(
                d0.k_max * d0.box_extent,
                d0.sigma_fine / d0.box_extent,
                self.tol,
            )
            self.proxy_order: int = max(p_root, p_diff)
        else:
            self.proxy_order = p_root
        self.n_p: int = self.proxy_order**3

        # Cached 1D proxy transfer matrices (shared across all levels!)
        (
            self._den2pc,
            self._pc2pot,
            self._c2p_0,
            self._c2p_1,
            self._p2c_0,
            self._p2c_1,
        ) = _build_dmk_1d_transfer_mats(self.quad_order, self.proxy_order)
        # Fused leaf<->parent 1D operators (5x faster upward/downward leaf passes!)
        self._leaf2p_0 = np.ascontiguousarray(
            self._c2p_0 @ self._den2pc, dtype=np.float64
        )
        self._leaf2p_1 = np.ascontiguousarray(
            self._c2p_1 @ self._den2pc, dtype=np.float64
        )
        self._p2leaf_0 = np.ascontiguousarray(
            self._pc2pot @ self._p2c_0, dtype=np.float64
        )
        self._p2leaf_1 = np.ascontiguousarray(
            self._pc2pot @ self._p2c_1, dtype=np.float64
        )

        def _make_fused_leaf_pw(
            pw_mats: tuple[np.ndarray, ...],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
            if (self.quad_order & 1) != 0:
                return None
            c_f, s_f, c_i, s_i = pw_mats[0], pw_mats[1], pw_mats[2], pw_mats[3]
            ph = self.proxy_order // 2
            qh = self.quad_order // 2
            d_ev = self._den2pc[:ph, :qh] + self._den2pc[ph:, :qh][::-1, :]
            d_od = self._den2pc[:ph, :qh] - self._den2pc[ph:, :qh][::-1, :]
            m_ev = self._pc2pot[:qh, :ph] + self._pc2pot[:qh, ph:][:, ::-1]
            m_od = self._pc2pot[:qh, :ph] - self._pc2pot[:qh, ph:][:, ::-1]
            return (
                np.ascontiguousarray(c_f @ d_ev, dtype=np.float64),
                np.ascontiguousarray(s_f @ d_od, dtype=np.float64),
                np.ascontiguousarray(m_ev @ c_i, dtype=np.float64),
                np.ascontiguousarray(m_od @ s_i, dtype=np.float64),
            )

        # Cached PW transforms and real half-spectrum kernel FT tables
        self._root_pw_mats = _build_dmk_sym_pw_mats(
            self.proxy_order,
            self.plan.root_level.n_pw,
            self.plan.root_level.h_pw * self.plan.root_level.box_extent,
        )
        self._root_leaf_pw = _make_fused_leaf_pw(self._root_pw_mats)
        self._root_kft = self._build_half_kft(
            self.plan.root_level.k_1d,
            self.plan.root_level.h_pw,
            is_root=True,
            sigma_fine=self.plan.root_level.sigma_fine,
            sigma_coarse=math.inf,
        )

        self._diff_pw_mats: list[Any] = []
        self._diff_leaf_pw: list[Any] = []
        self._diff_kft: list[np.ndarray] = []
        for dspec in self.plan.diff_levels:
            pm = _build_dmk_sym_pw_mats(
                self.proxy_order,
                dspec.n_pw,
                dspec.h_pw * dspec.box_extent,
            )
            self._diff_pw_mats.append(pm)
            self._diff_leaf_pw.append(_make_fused_leaf_pw(pm))
            self._diff_kft.append(
                self._build_half_kft(
                    dspec.k_1d,
                    dspec.h_pw,
                    is_root=False,
                    sigma_fine=dspec.sigma_fine,
                    sigma_coarse=dspec.sigma_coarse,
                )
            )

        # Prebuild level metadata for streaming upward/downward and PW passes
        self._level_box_is_leaf: list[np.ndarray] = []
        self._level_box_slot: list[np.ndarray] = []
        self._level_int_ranges: list[tuple[int, int]] = []
        self._parent_level_meta: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for lev in range(tree.n_levels):
            b0, b1 = int(tree.level_starts[lev]), int(tree.level_starts[lev + 1])
            isl = np.ascontiguousarray(tree.box_is_leaf[b0:b1], dtype=np.int32)
            slot = np.where(
                isl == 1,
                tree.box_to_leaf[b0:b1],
                tree.box_to_internal[b0:b1],
            ).astype(np.int32)
            self._level_box_is_leaf.append(isl)
            self._level_box_slot.append(np.ascontiguousarray(slot, dtype=np.int32))
            int_mask = isl == 0
            if np.any(int_mask):
                i_ids = tree.box_to_internal[b0:b1][int_mask]
                self._level_int_ranges.append((int(i_ids[0]), int(i_ids[-1]) + 1))
            else:
                self._level_int_ranges.append((0, 0))

            if lev < tree.max_level:
                # Internal boxes at this level
                int_mask = isl == 0
                if np.any(int_mask):
                    p_boxes = np.arange(b0, b1, dtype=np.int32)[int_mask]
                    p_int_ids = np.ascontiguousarray(
                        tree.box_to_internal[p_boxes], dtype=np.int32
                    )
                    n_p_lev = int(p_boxes.size)
                    ch_isl = np.full((n_p_lev, 8), -1, dtype=np.int32)
                    ch_slot = np.full((n_p_lev, 8), -1, dtype=np.int32)
                    for ip, pb in enumerate(p_boxes):
                        for oct_i in range(8):
                            cb = int(tree.box_children[pb, oct_i])
                            if cb >= 0:
                                if tree.box_is_leaf[cb] == 1:
                                    ch_isl[ip, oct_i] = 1
                                    ch_slot[ip, oct_i] = int(tree.box_to_leaf[cb])
                                else:
                                    ch_isl[ip, oct_i] = 0
                                    ch_slot[ip, oct_i] = int(
                                        tree.box_to_internal[cb]
                                    )
                    self._parent_level_meta[lev] = (p_int_ids, ch_isl, ch_slot)

        self._all_topos = tree.all_box_level_topologies()
        self._same_topos = tree.same_level_leaf_topologies()

        # Build local SOG engines for exact telescoping residual G_loc(sigma_loc):
        # - For leaves at level ell == max_level: residual sigma = sigma_{max_level}
        #   => sigma / b_ell = sigma_root / root_extent = 1 / beta_x.
        # - For leaves at level ell < max_level: they participated in diff level ell,
        #   so their residual sigma = sigma_{ell+1} = 0.5 * (b_ell / beta_x)!
        # - For cross-level touching pair (coarse ell, fine ell+1): both participated
        #   up to diff level ell, so residual sigma = 0.5 * (b_ell / beta_x)!
        self._sigma_ratio_finest: float = self.plan.sigma_root / tree.root_extent
        self._local_sog_finest: dict[int, FastSOGList1Engine] = {}
        self._local_sog_coarse: dict[int, FastSOGList1Engine] = {}
        need_cross = not tree.is_uniform

        if self.kernel == "laplace":
            exp_fin = _build_dmk_local_sog_expansion(
                self.quad_order, self._sigma_ratio_finest, 0.0, self.tol
            )
            self._unit_local_finest = FastSOGList1Engine(
                self.quad_order,
                kernel="laplace",
                kappa=0.0,
                box_extent=1.0,
                tol=self.tol,
                cross_level=False,
                custom_expansion=exp_fin,
            )
            self._local_sog_finest[tree.max_level] = self._unit_local_finest

            if need_cross:
                exp_crs = _build_dmk_local_sog_expansion(
                    self.quad_order,
                    0.5 * self._sigma_ratio_finest,
                    0.0,
                    self.tol,
                    cross_level_margin=True,
                )
                self._unit_local_coarse: FastSOGList1Engine | None = (
                    FastSOGList1Engine(
                        self.quad_order,
                        kernel="laplace",
                        kappa=0.0,
                        box_extent=1.0,
                        tol=self.tol,
                        cross_level=True,
                        custom_expansion=exp_crs,
                    )
                )
                for lev in self._same_topos:
                    if lev < tree.max_level:
                        self._local_sog_coarse[lev] = self._unit_local_coarse
            else:
                self._unit_local_coarse = None
        else:
            self._unit_local_finest = None
            self._unit_local_coarse = None
            # Finest leaf level
            if tree.max_level in self._same_topos:
                h_max = tree.root_extent * (0.5**tree.max_level)
                exp_fin = _build_dmk_local_sog_expansion(
                    self.quad_order,
                    self._sigma_ratio_finest,
                    self.kappa * h_max,
                    self.tol,
                )
                self._local_sog_finest[tree.max_level] = FastSOGList1Engine(
                    self.quad_order,
                    kernel="yukawa",
                    kappa=self.kappa,
                    box_extent=h_max,
                    tol=self.tol,
                    cross_level=False,
                    custom_expansion=exp_fin,
                )
            # Coarser leaf levels and cross-level coarse levels
            coarse_levels = {lev for lev in self._same_topos if lev < tree.max_level}
            if need_cross:
                for grp in (tree.cross_list1_c2f, tree.cross_list1_f2c):
                    if grp.n_pairs > 0:
                        coarse_levels.update(
                            int(x) for x in np.unique(grp.pair_coarse_level)
                        )
            for lev in sorted(coarse_levels):
                h_l = tree.root_extent * (0.5**lev)
                exp_crs = _build_dmk_local_sog_expansion(
                    self.quad_order,
                    0.5 * self._sigma_ratio_finest,
                    self.kappa * h_l,
                    self.tol,
                    cross_level_margin=True,
                )
                self._local_sog_coarse[lev] = FastSOGList1Engine(
                    self.quad_order,
                    kernel="yukawa",
                    kappa=self.kappa,
                    box_extent=h_l,
                    tol=self.tol,
                    cross_level=True,
                    custom_expansion=exp_crs,
                )

        self._dmk_buf_pool: dict[
            tuple[str, tuple[int, ...]], np.ndarray
        ] = {}
        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: ParetoVolumeTiming | None = None

    def _dmk_tmp(self, slot: str, shape: tuple[int, ...]) -> np.ndarray:
        """Return a reusable scratch buffer for small DMK tensors (<= 1 MiB)."""
        nbytes = 8
        for d in shape:
            nbytes *= d
        if nbytes <= 1_000_000:
            key = (slot, shape)
            arr = self._dmk_buf_pool.get(key)
            if arr is not None:
                return arr
            arr = np.empty(shape, dtype=np.float64)
            if len(self._dmk_buf_pool) < 12:
                self._dmk_buf_pool[key] = arr
            return arr
        return np.empty(shape, dtype=np.float64)

    def _build_half_kft(
        self,
        k_1d: np.ndarray,
        h_pw: float,
        *,
        is_root: bool,
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Build real half-spectrum ``(npw, npw, nh)`` kernel FT table."""
        n_pw = int(k_1d.size)
        m_half = n_pw // 2
        k_half = k_1d[m_half:]  # k_z >= 0, length nh
        kx, ky, kz = np.meshgrid(k_1d, k_1d, k_half, indexing="ij")
        if is_root:
            r_trunc = math.sqrt(3.0) * self.tree.root_extent
            hat = np.asarray(
                _eval_pareto_root_fourier_3d(
                    self.kernel, self.kappa, (kx, ky, kz), sigma_fine, r_trunc
                ),
                dtype=np.float64,
            )
        else:
            hat = np.asarray(
                _eval_pareto_diff_fourier_3d(
                    self.kernel, self.kappa, (kx, ky, kz), sigma_fine, sigma_coarse
                ),
                dtype=np.float64,
            )
        # Fold (h_pw / (2*pi))^3 weight and half-spectrum factor (1 at kz=0, 2 else)
        q_scale = (float(h_pw) / (2.0 * math.pi)) ** 3
        kft = hat * q_scale
        kft[:, :, 1:] *= 2.0
        return np.ascontiguousarray(kft, dtype=np.float64)

    def _run_pw_level_numpy(
        self,
        lev: int,
        topo: SparseSweepTopology,
        pw_mats: tuple[np.ndarray, ...],
        kft: np.ndarray,
        f_2d: np.ndarray,
        int_pc: np.ndarray,
        int_pp: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Pure-NumPy exact reference for one DMK plane-wave level."""
        return _run_pw_level_numpy_impl(
            self,
            lev,
            topo,
            pw_mats,
            kft,
            f_2d,
            int_pc,
            int_pp,
            out,
        )

    def _run_dmk_upward_loopty(
        self,
        p_int_ids: np.ndarray,
        ch_isl: np.ndarray,
        ch_slot: np.ndarray,
        leaf_vol: float,
        f_2d: np.ndarray,
        int_buf: np.ndarray,
    ) -> None:
        """Execute DMK upward child->parent proxy pass via Loopty Native-C."""
        return _run_dmk_upward_loopty_impl(
            self,
            p_int_ids,
            ch_isl,
            ch_slot,
            leaf_vol,
            f_2d,
            int_buf,
        )

    def _run_dmk_downward_loopty(
        self,
        p_int_ids: np.ndarray,
        ch_isl: np.ndarray,
        ch_slot: np.ndarray,
        int_buf: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Execute DMK downward parent->child proxy pass via Loopty Native-C."""
        return _run_dmk_downward_loopty_impl(
            self,
            p_int_ids,
            ch_isl,
            ch_slot,
            int_buf,
            out,
        )

    def _run_pw_level_loopty(
        self,
        topo: SparseSweepTopology,
        isl: np.ndarray,
        slot: np.ndarray,
        i0_l: int,
        leaf_vol: float,
        pw_mats: tuple[np.ndarray, ...],
        lf_mats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        kft: np.ndarray,
        f_2d: np.ndarray,
        pc_lev: np.ndarray,
        int_buf: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Execute one DMK plane-wave level pass via Loopty Native-C kernels."""
        return _run_pw_level_loopty_impl(
            self,
            topo,
            isl,
            slot,
            i0_l,
            leaf_vol,
            pw_mats,
            lf_mats,
            kft,
            f_2d,
            pc_lev,
            int_buf,
            out,
        )

    def solve(self, f_leaves: np.ndarray) -> np.ndarray:
        """Evaluate the 3D volume potential on leaf densities *f_leaves*.

        :arg f_leaves: Nodal source values of shape ``(n_leaves, q^3)`` or
            flat ``(n_dof,)``.
        :returns: Volume potential matching the shape of *f_leaves*.
        """
        arr = np.asarray(f_leaves, dtype=np.float64)
        orig_shape = arr.shape
        if arr.ndim == 1 and arr.size == self.n_dof:
            f_2d = np.ascontiguousarray(
                arr.reshape(self.n_leaves, self.n_q), dtype=np.float64
            )
        elif arr.shape == (self.n_leaves, self.n_q):
            f_2d = np.ascontiguousarray(arr, dtype=np.float64)
        else:
            raise ValueError(
                f"Expected f_leaves shape {(self.n_leaves, self.n_q)} or "
                f"({self.n_dof},), got {arr.shape}"
            )

        t_tot0 = time.perf_counter()
        out = np.zeros((self.n_leaves, self.n_q), dtype=np.float64)
        use_native = (
            self.backend in ("auto", "c") and pareto_native_c_available()
        )
        if self.backend == "c" and not use_native:
            raise RuntimeError(
                "Compiled Loopty Pareto backend requested but unavailable"
            )

        counted_flops = 0
        p_ord = self.proxy_order
        q = self.quad_order

        # 1. Far-field DMK: upward c2p -> root & diff PW passes -> downward p2c
        # Uses ONE shared internal proxy buffer (halving internal memory!)
        t_far0 = time.perf_counter()
        n_int = self.tree.n_internal
        int_buf = np.zeros((max(n_int, 1), self.n_p), dtype=np.float64)

        # 1a. Upward pass (streaming leaf den2pc + c2p into internal boxes)
        for plev in range(self.tree.max_level - 1, -1, -1):
            meta = self._parent_level_meta.get(plev)
            if meta is None:
                continue
            p_int_ids, ch_isl, ch_slot = meta
            leaf_vol = (self.tree.root_extent * (0.5 ** (plev + 1))) ** 3
            if use_native:
                self._run_dmk_upward_loopty(
                    p_int_ids, ch_isl, ch_slot, leaf_vol, f_2d, int_buf
                )
            else:
                for ip in range(int(p_int_ids.size)):
                    p_out = int_buf[int(p_int_ids[ip])].reshape(p_ord, p_ord, p_ord)
                    for oct_i in range(8):
                        kind = int(ch_isl[ip, oct_i])
                        if kind < 0:
                            continue
                        slot = int(ch_slot[ip, oct_i])
                        if kind == 1:
                            fb = f_2d[slot].reshape(q, q, q)
                            src_pc = leaf_vol * np.einsum(
                                "ai,bj,ck,ijk->abc",
                                self._den2pc,
                                self._den2pc,
                                self._den2pc,
                                fb,
                            )
                        else:
                            src_pc = int_buf[slot].reshape(p_ord, p_ord, p_ord)
                        mx = self._c2p_1 if (oct_i & 4) else self._c2p_0
                        my = self._c2p_1 if (oct_i & 2) else self._c2p_0
                        mz = self._c2p_1 if (oct_i & 1) else self._c2p_0
                        p_out += np.einsum("ai,bj,ck,ijk->abc", mx, my, mz, src_pc)
            n_ch_leaf = int(np.sum(ch_isl == 1))
            n_ch_int = int(np.sum(ch_isl == 0))
            counted_flops += (
                n_ch_leaf * 2 * (q**2 * p_ord * q + q * p_ord**2 * q + p_ord**3 * q)
            )
            counted_flops += n_ch_int * 6 * (p_ord**4)

        # 1b. Root-level PW pass (G_root(sigma_root) on root box 0)
        root_topo = self._all_topos[0]
        i0_0, i1_0 = self._level_int_ranges[0]
        pc_lev0 = (
            np.ascontiguousarray(int_buf[i0_0:i1_0].copy())
            if i1_0 > i0_0
            else np.zeros((1, self.n_p), dtype=np.float64)
        )
        if i1_0 > i0_0:
            int_buf[i0_0:i1_0] = 0.0
        if use_native:
            self._run_pw_level_loopty(
                root_topo,
                self._level_box_is_leaf[0],
                self._level_box_slot[0],
                i0_0,
                self.tree.root_extent**3,
                self._root_pw_mats,
                self._root_leaf_pw,
                self._root_kft,
                f_2d,
                pc_lev0,
                int_buf,
                out,
            )
        else:
            self._run_pw_level_numpy(
                -1,
                root_topo,
                self._root_pw_mats,
                self._root_kft,
                f_2d,
                pc_lev0,
                int_buf,
                out,
            )
        npw_r = self.plan.root_level.n_pw
        counted_flops += 2 * (
            p_ord**3 * npw_r + p_ord**2 * npw_r**2 + p_ord * npw_r**3
        )

        # 1c. Difference-level PW passes (levels 0 .. max_level - 1)
        for lev, dspec in enumerate(self.plan.diff_levels):
            topo = self._all_topos[lev]
            leaf_vol = (self.tree.root_extent * (0.5**lev)) ** 3
            i0_l, i1_l = self._level_int_ranges[lev]
            if lev == 0:
                pc_lev = pc_lev0
            else:
                pc_lev = (
                    np.ascontiguousarray(int_buf[i0_l:i1_l].copy())
                    if i1_l > i0_l
                    else np.zeros((1, self.n_p), dtype=np.float64)
                )
                if i1_l > i0_l:
                    int_buf[i0_l:i1_l] = 0.0
            if use_native:
                self._run_pw_level_loopty(
                    topo,
                    self._level_box_is_leaf[lev],
                    self._level_box_slot[lev],
                    i0_l,
                    leaf_vol,
                    self._diff_pw_mats[lev],
                    self._diff_leaf_pw[lev],
                    self._diff_kft[lev],
                    f_2d,
                    pc_lev,
                    int_buf,
                    out,
                )
            else:
                # Reconstruct full-index view for NumPy reference
                pc_full = np.zeros_like(int_buf)
                if i1_l > i0_l:
                    pc_full[i0_l:i1_l] = pc_lev
                self._run_pw_level_numpy(
                    lev,
                    topo,
                    self._diff_pw_mats[lev],
                    self._diff_kft[lev],
                    f_2d,
                    pc_full,
                    int_buf,
                    out,
                )
            if lev != 0:
                del pc_lev
            self._dmk_buf_pool.clear()
            npw_d = dspec.n_pw
            n_l_lev = int(np.sum(self._level_box_is_leaf[lev] == 1))
            n_i_lev = topo.n_s0 - n_l_lev
            counted_flops += (
                n_i_lev
                * 2
                * (p_ord**3 * npw_d + p_ord**2 * npw_d**2 + p_ord * npw_d**3)
            )
            counted_flops += (
                n_l_lev * 2 * (q**3 * npw_d + q**2 * npw_d**2 + q * npw_d**3)
            )
            counted_flops += topo.n_s0 * 18 * (npw_d * npw_d * ((npw_d + 1) // 2))

        # 1d. Downward pass (p2c + streaming leaf pc2pot)
        for plev in range(self.tree.max_level):
            meta = self._parent_level_meta.get(plev)
            if meta is None:
                continue
            p_int_ids, ch_isl, ch_slot = meta
            if use_native:
                self._run_dmk_downward_loopty(
                    p_int_ids, ch_isl, ch_slot, int_buf, out
                )
            else:
                for ip in range(int(p_int_ids.size)):
                    p_in = int_buf[int(p_int_ids[ip])].reshape(p_ord, p_ord, p_ord)
                    for oct_i in range(8):
                        kind = int(ch_isl[ip, oct_i])
                        if kind < 0:
                            continue
                        slot = int(ch_slot[ip, oct_i])
                        mx = self._p2c_1 if (oct_i & 4) else self._p2c_0
                        my = self._p2c_1 if (oct_i & 2) else self._p2c_0
                        mz = self._p2c_1 if (oct_i & 1) else self._p2c_0
                        ch_pp = np.einsum("ai,bj,ck,ijk->abc", mx, my, mz, p_in)
                        if kind == 1:
                            u_l = np.einsum(
                                "ai,bj,ck,ijk->abc",
                                self._pc2pot,
                                self._pc2pot,
                                self._pc2pot,
                                ch_pp,
                            )
                            out[slot] += u_l.ravel()
                        else:
                            int_buf[slot] += ch_pp.ravel()
            n_ch_leaf = int(np.sum(ch_isl == 1))
            n_ch_int = int(np.sum(ch_isl == 0))
            counted_flops += (
                n_ch_leaf
                * 2
                * (p_ord**2 * q * p_ord + p_ord * q**2 * p_ord + q**3 * p_ord)
            )
            counted_flops += n_ch_int * 6 * (p_ord**4)
        t_far = time.perf_counter() - t_far0
        # Release internal proxy buffers before local SOG residual allocation
        del int_buf, pc_lev0
        self._dmk_buf_pool.clear()

        # 2. Local List-1 residual (same-level via FastSOGList1Engine)
        t_near0 = time.perf_counter()
        for lev, (lids, topo) in self._same_topos.items():
            eng = (
                self._local_sog_finest[lev]
                if lev == self.tree.max_level
                else self._local_sog_coarse[lev]
            )
            h_l = self.tree.root_extent * (0.5**lev)
            out_scale = (h_l * h_l) if self.kernel == "laplace" else 1.0
            if lids.size == self.n_leaves:
                eng.apply_sparse_level(
                    topo, f_2d, out_s0=out, out_scale=out_scale, backend=self.backend
                )
            else:
                f_sub = np.ascontiguousarray(f_2d[lids], dtype=np.float64)
                u_sub = eng.apply_sparse_level(
                    topo, f_sub, out_scale=out_scale, backend=self.backend
                )
                out[lids] += u_sub
                del f_sub, u_sub
            eng._sog_ws_cache.clear()
            counted_flops += eng.flop_report().total_flops_per_box * int(lids.size)
        t_near = time.perf_counter() - t_near0

        # 3. Touching cross-level List-1 residual (ZERO List-3, ZERO List-4!)
        t_cross0 = time.perf_counter()
        if not self.tree.is_uniform:
            cross_groups: tuple[
                tuple[Literal["c2f", "f2c"], CrossLevelPairGroup], ...
            ] = (
                ("c2f", self.tree.cross_list1_c2f),
                ("f2c", self.tree.cross_list1_f2c),
            )
            for direction, grp in cross_groups:
                if grp.n_pairs == 0:
                    continue
                if self.kernel == "laplace":
                    assert self._unit_local_coarse is not None
                    h_c = self.tree.root_extent * (
                        0.5 ** grp.pair_coarse_level.astype(np.float64)
                    )
                    scales = np.ascontiguousarray(h_c * h_c, dtype=np.float64)
                    self._unit_local_coarse.apply_cross_level(
                        direction,
                        grp.tgt_leaf_ids,
                        grp.group_starts,
                        grp.pair_src_leaf,
                        grp.pair_sx,
                        grp.pair_sy,
                        grp.pair_sz,
                        scales,
                        f_2d,
                        out,
                        backend=self.backend,
                    )
                    counted_flops += (
                        grp.n_pairs
                        * 6
                        * (q**4)
                        * max(1, self._unit_local_coarse.n_terms // 2)
                    )
                else:
                    for c_lev in np.unique(grp.pair_coarse_level):
                        cl = int(c_lev)
                        eng = self._local_sog_coarse[cl]
                        h_c = self.tree.root_extent * (0.5**cl)
                        rows: list[tuple[int, int, int, int, int]] = []
                        for g in range(int(grp.tgt_leaf_ids.size)):
                            tl = int(grp.tgt_leaf_ids[g])
                            for ip in range(
                                int(grp.group_starts[g]),
                                int(grp.group_starts[g + 1]),
                            ):
                                if int(grp.pair_coarse_level[ip]) == cl:
                                    rows.append(
                                        (
                                            tl,
                                            int(grp.pair_src_leaf[ip]),
                                            int(grp.pair_sx[ip]),
                                            int(grp.pair_sy[ip]),
                                            int(grp.pair_sz[ip]),
                                        )
                                    )
                        if not rows:
                            continue
                        tgts: list[int] = []
                        starts: list[int] = [0]
                        srcs, sxs, sys_, szs = [], [], [], []
                        prev_t = -1
                        for t, s, sx, sy, sz in rows:
                            if t != prev_t:
                                if prev_t >= 0:
                                    starts.append(len(srcs))
                                tgts.append(t)
                                prev_t = t
                            srcs.append(s)
                            sxs.append(sx)
                            sys_.append(sy)
                            szs.append(sz)
                        starts.append(len(srcs))
                        scales = np.full(len(srcs), h_c * h_c, dtype=np.float64)
                        eng.apply_cross_level(
                            direction,
                            np.ascontiguousarray(tgts, dtype=np.int32),
                            np.ascontiguousarray(starts, dtype=np.int32),
                            np.ascontiguousarray(srcs, dtype=np.int32),
                            np.ascontiguousarray(sxs, dtype=np.int32),
                            np.ascontiguousarray(sys_, dtype=np.int32),
                            np.ascontiguousarray(szs, dtype=np.int32),
                            scales,
                            f_2d,
                            out,
                            backend=self.backend,
                        )
                        counted_flops += (
                            len(srcs) * 6 * (q**4) * max(1, eng.n_terms // 2)
                        )
        t_cross = time.perf_counter() - t_cross0

        t_tot = time.perf_counter() - t_tot0
        self.last_timing = ParetoVolumeTiming(
            setup_s=self.setup_time_s,
            near_s=t_near,
            far_s=t_far,
            cross_level_s=t_cross,
            total_s=t_tot,
            counted_flops=counted_flops,
            attained_gflops=(counted_flops / max(t_tot, 1.0e-12)) * 1.0e-9,
            peak_rss_mb=_read_vmhwm_mb(),
            n_boxes=self.tree.n_boxes,
            n_leaves=self.n_leaves,
            n_dof=self.n_dof,
        )
        return out.reshape(orig_shape)
