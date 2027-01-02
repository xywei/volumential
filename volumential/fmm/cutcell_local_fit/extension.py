# SPDX-License-Identifier: MIT
"""Tiny-leaf lender rule and uniform-grid curved-cell local extension."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from volumential.fmm._cutcell_core.basis import (
    _LENDER_SEARCH_LIMIT,
    _MAX_NOISE_GAIN,
    _OVERSAMPLED_M_CALL,
    _OVERSAMPLED_MIN_PIECE_POINTS,
    _estimate_inner_leaf_eta,
    _interp_leaf_nodes_to_points,
    _map_parallel,
    _rho_bernstein,
    select_order_adaptive_params,
)
from volumential.fmm.cutcell_local_fit._extension_setup import (
    LenderReachData,  # noqa: F401
    _build_cut_cell_r3_samples_impl,
    _build_cut_neighbors_impl,
    _build_outside_layer_impl,
    _classify_uniform_grid,
    _collect_r3_neighborhood_impl,
    _compute_lender_reach,  # noqa: F401
    _connected_inside_nodes_impl,
    _connected_oversampled_samples_impl,
    _fill_layer_density,
    _max_sprime_used,
    _precompute_tiny_reach_impl,
    _sample_active_nodes,
    _sample_r3_for_cuts,
    _solve_cut_fits_common,
    select_lender_and_degree,
)
from volumential.fmm.cutcell_local_fit._normal_hybrid import (
    NormalCollarRecord,
    build_normal_collar_records,
    compute_sample_normals,
    evaluate_normal_hybrid_leaves,
    load_extension_geometry,
    save_extension_geometry,
)
from volumential.fmm.cutcell_local_fit.benchmarks import add_nodal_noise
from volumential.fmm.cutcell_local_fit.local_fit import (
    CutCellFitRecord,
    CutPieceGeometry,
    _fit_single_cut_leaf,
    compute_cut_piece,
)
from volumential.fmm.cutcell_local_fit.panels import FaceJumpIndex
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
)


@dataclass(frozen=True)
class ExtensionDiagnostics:
    """Section 8.2 diagnostic flags and measured quantities for an extension."""

    leaf_eta_flag: bool
    borrow_flag: bool
    leaf_geo_flag: bool
    sprime_flag: bool
    noisy_flag: bool
    unresolved_flag: bool
    max_leaf_eta: float
    max_borrow_metric: float
    max_near_face_jump_h2: float
    max_sprime_used: float
    n_tiny_leaves: int
    n_borrowed_leaves: int
    n_corrected_leaves: int = 0
    n_normal_hybrid_leaves: int = 0

    @property
    def any_flagged(self) -> bool:
        """Whether any diagnostic flag was raised."""
        return any((
            self.leaf_eta_flag, self.borrow_flag, self.leaf_geo_flag,
            self.sprime_flag, self.noisy_flag, self.unresolved_flag,
        ))


@dataclass(frozen=True)
class LocalExtensionResult:
    """Output of :meth:`LocalCutCellExtension.extend`."""

    density_filled: np.ndarray
    leaf_lower: np.ndarray
    leaf_h: np.ndarray
    leaf_grid_ijk: np.ndarray
    nodes_filled: np.ndarray
    chosen_lender: np.ndarray
    chosen_degree: np.ndarray
    leaf_eta_total: np.ndarray
    eta_abs: float
    diagnostics: ExtensionDiagnostics


class LocalCutCellExtension:
    """Uniform-grid curved-cell local extension with local_fit / normal_hybrid."""

    def __init__(
        self, surface: ParametricSurface3D, n_per_axis: int = 16, *,
        outside_layer_width: float = 1.75,
        lender_search_limit: float = _LENDER_SEARCH_LIMIT, margin: int = 2,
        piece_gauss_order: int = 6, enforce_sprime_on_select: bool = False,
        oversample_cut_cells: bool | None = None,
        cut_cell_samples: int | None = None,
        connected_sample_mode: Literal["lattice", "graph"] = "lattice",
        tol: float | None = None,
        mode: Literal["local_fit", "normal_hybrid"] = "local_fit",
        workers: int = 1,
    ) -> None:
        if mode not in ("local_fit", "normal_hybrid"):
            raise ValueError(f"unsupported extension mode {mode!r}")
        if connected_sample_mode not in ("lattice", "graph"):
            raise ValueError(
                f"unsupported connected_sample_mode {connected_sample_mode!r}"
            )
        self.mode, self.tol = mode, (None if tol is None else float(tol))
        self.max_degree, auto_m, self.allow_nodal_correction = (
            select_order_adaptive_params(self.tol) if self.tol is not None
            else (None, _OVERSAMPLED_M_CALL, True)
        )
        self.oversample_cut_cells = (
            (self.tol is not None or mode == "normal_hybrid")
            if oversample_cut_cells is None else bool(oversample_cut_cells)
        )
        self.cut_cell_samples = (
            auto_m if cut_cell_samples is None else int(cut_cell_samples)
        )
        if self.cut_cell_samples <= 0:
            raise ValueError("cut_cell_samples must be positive")
        self.surface = surface
        self.n_per_axis, self.margin = int(n_per_axis), int(margin)
        self.h = 2.0 / float(self.n_per_axis)
        self.origin = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
        self.outside_layer_width = float(outside_layer_width)
        self.lender_search_limit = float(lender_search_limit)
        self.connected_sample_mode = connected_sample_mode
        self._workers = max(1, int(workers))
        self._enforce_sprime_on_select = bool(enforce_sprime_on_select)
        self.sample_spacing = 0.15 * self.h
        self.surface.ensure_samples(self.sample_spacing)
        self._sample_normals = compute_sample_normals(
            self.surface, self.sample_spacing
        )
        self._grid_n = self.n_per_axis + 2 * self.margin
        (
            all_ijk, all_lo, cls, center_depth, self.body_scale,
            self.inner_grid_ids, self.cut_grid_ids, self._grid_to_active,
            self._active_ijk, self._active_lo, self.active_inside,
        ) = _classify_uniform_grid(
            self.surface, self.n_per_axis, self.margin, self.h, self.origin,
            self.sample_spacing, self._sample_normals,
        )
        self.n_inner, self.n_cut = len(self.inner_grid_ids), len(self.cut_grid_ids)
        self._cut_sample_coords = np.zeros((0, 3))
        self._cut_sample_offsets = np.zeros(self.n_cut + 1, np.int64)
        self._cut_sample_starts = np.zeros(self.n_cut, np.int64)
        self._cut_sample_ends = np.zeros(self.n_cut, np.int64)
        self._hybrid_sample_coords = np.zeros((0, 3))
        self.normal_collars: list[NormalCollarRecord | None] = [None] * self.n_cut
        min_pts = (
            _OVERSAMPLED_MIN_PIECE_POINTS
            if (self.oversample_cut_cells and self.allow_nodal_correction) else None
        )
        base_ord = (
            max(int(piece_gauss_order), 6)
            if (self.oversample_cut_cells and self.mode == "local_fit")
            else int(piece_gauss_order)
        )
        self._setup_cut_fits(base_ord, min_pts)
        self.n_source_samples = (
            self.n_inner * _NODES_PER_BOX + len(self._cut_sample_coords)
            if self.oversample_cut_cells
            else (self.n_inner + self.n_cut) * _NODES_PER_BOX
        )
        self.shares = np.array([p.share for p in self.pieces])
        self.volumes = np.array([p.volume for p in self.pieces])
        self.outside_grid_ids, self.outside_donors = _build_outside_layer_impl(
            self, all_ijk, all_lo, cls, center_depth
        )
        self.n_outside = len(self.outside_grid_ids)
        self.n_filled = self.n_inner + self.n_cut + self.n_outside
        self.filled_ijk = np.concatenate(
            [self._active_ijk, all_ijk[self.outside_grid_ids]]
        )
        self.filled_lo = np.concatenate(
            [self._active_lo, all_lo[self.outside_grid_ids]]
        )
        self.filled_h = np.full(self.n_filled, self.h)
        self.layer_donor_cut = np.concatenate(
            [np.arange(self.n_cut, dtype=np.int64), self.outside_donors]
        )
        no_fit = np.array([
            self.fits[k] is None and self.normal_collars[k] is None
            for k in range(self.n_cut)
        ], bool)
        self.tiny_indices = np.flatnonzero(
            (self.shares < self.lender_search_limit) | no_fit
        )
        self.neighbor_cuts = _build_cut_neighbors_impl(self)
        self.reach_by_tiny = _precompute_tiny_reach_impl(self)

    def _map_cuts(
        self, fn: Callable[[int], object], indices: Sequence[int]
    ) -> list[object]:
        return _map_parallel(fn, indices, self._workers)

    def _set_r3_samples(self, cut_subset: set[int] | None = None) -> None:
        coords, offs = _build_cut_cell_r3_samples_impl(
            self, workers=self._workers, cut_subset=cut_subset
        )
        self._cut_sample_coords, self._cut_sample_offsets = coords, offs
        self._cut_sample_starts = offs[:-1].copy()
        self._cut_sample_ends = offs[1:].copy()

    def _piece_for_cut(
        self, k: int, n_gauss: int, min_points: int | None = None
    ) -> CutPieceGeometry:
        return compute_cut_piece(
            self.surface, self._active_lo[self.n_inner + k], self.h,
            n_gauss=n_gauss, sample_spacing=self.sample_spacing,
            min_points=min_points, sample_normals=self._sample_normals,
        )

    def _setup_cut_fits(self, base_order: int, min_pts_over: int | None) -> None:
        if self.mode == "normal_hybrid":
            g_low = min(base_order, 3)
            self.pieces = self._map_cuts(
                lambda k: self._piece_for_cut(k, g_low), range(self.n_cut)
            )  # type: ignore[assignment]
            self.normal_collars, self._hybrid_sample_coords = (
                build_normal_collar_records(
                    self.surface, self.pieces, self._active_lo[self.n_inner :],
                    self.active_inside[self.n_inner :], self.h,
                    sample_spacing=self.sample_spacing,
                    sample_normals=self._sample_normals,
                    lender_search_limit=self.lender_search_limit, tol=self.tol,
                )
            )
            fb_cuts = [
                k for k in range(self.n_cut) if self.normal_collars[k] is None
            ]
            if self.oversample_cut_cells and fb_cuts:
                self._set_r3_samples(_collect_r3_neighborhood_impl(self, fb_cuts))
            self.fits: list[CutCellFitRecord | None] = [None] * self.n_cut
            if fb_cuts:
                def _fb_one(k: int):
                    pk = self.pieces[k]
                    if (
                        self.oversample_cut_cells and pk.volume > 0.0
                        and min_pts_over is not None
                        and len(pk.points) < min_pts_over
                    ):
                        pk = self._piece_for_cut(k, max(base_order, 6), min_pts_over)
                    return k, pk, self._fit_one_cut_from_piece(k, pk)
                for kf, pf, ff in self._map_cuts(_fb_one, fb_cuts):  # type: ignore[misc]
                    self.pieces[kf], self.fits[kf] = pf, ff
            return
        if self.oversample_cut_cells and self.n_cut > 0:
            self._set_r3_samples()
        built = self._map_cuts(
            lambda k: (
                p := self._piece_for_cut(k, base_order, min_pts_over),
                self._fit_one_cut_from_piece(k, p),
            ),
            range(self.n_cut),
        )
        self.pieces = [it[0] for it in built]  # type: ignore[index,assignment]
        self.fits = [it[1] for it in built]  # type: ignore[index,assignment]

    def _fit_one_cut_from_piece(
        self, k: int, piece: CutPieceGeometry
    ) -> CutCellFitRecord | None:
        om = ~self.active_inside[self.n_inner + k]
        out_n = self._active_lo[self.n_inner + k][None, :] + self.h * _BOX_NODES[om]
        q_impl = (
            _connected_oversampled_samples_impl if self.oversample_cut_cells
            else _connected_inside_nodes_impl
        )
        return _fit_single_cut_leaf(
            k, piece, lambda bl, bh: q_impl(self, k, piece, bl, bh),
            out_n, self.body_scale,
            enforce_sprime_on_select=self._enforce_sprime_on_select,
            oversampled=self.oversample_cut_cells, max_degree=self.max_degree,
            allow_nodal_correction=self.allow_nodal_correction, target_tol=self.tol,
        )

    def save_geometry(
        self, path: str | pathlib.Path, *, compressed: bool = False
    ) -> pathlib.Path:
        """Save all geometry-only precomputation to *path* (``.npz``)."""
        return save_extension_geometry(self, path, compressed=compressed)

    @classmethod
    def load_geometry(
        cls, path: str | pathlib.Path, surface: ParametricSurface3D, *,
        workers: int = 1,
    ) -> LocalCutCellExtension:
        """Reload a geometry-only extension saved by :meth:`save_geometry`."""
        return load_extension_geometry(path, surface, workers=workers)

    @property
    def source_sample_coords(self) -> np.ndarray:
        """Return 3D coordinates of all source samples used by :meth:`extend`."""
        if self.oversample_cut_cells:
            lo = self._active_lo[: self.n_inner, None, :]
            inner_pts = (lo + self.h * _BOX_NODES[None, :, :]).reshape(-1, 3)
            if len(self._cut_sample_coords) == 0:
                return inner_pts
            return np.concatenate([inner_pts, self._cut_sample_coords])
        pts = self._active_lo[:, None, :] + self.h * _BOX_NODES[None, :, :]
        return pts.reshape(-1, 3)

    def sample_source_samples(
        self, rhs_fn: Callable[[np.ndarray], np.ndarray], *,
        noise_eps: float = 0.0, noise_seed: int = 79,
    ) -> np.ndarray:
        """Evaluate *rhs_fn* on all oversampled source points."""
        vals = np.asarray(rhs_fn(self.source_sample_coords), float).reshape(-1)
        if noise_eps > 0.0:
            return add_nodal_noise(vals, noise_eps, noise_seed)
        return vals

    def sample_source_nodes(
        self, rhs_fn: Callable[[np.ndarray], np.ndarray], *,
        noise_eps: float = 0.0, noise_seed: int = 79,
    ) -> np.ndarray:
        """Evaluate *rhs_fn* on all interior nodes (inner then cut)."""
        return _sample_active_nodes(
            self._active_lo, self.h, self.active_inside, rhs_fn,
            noise_eps, noise_seed,
        )

    def extend(
        self, rhs_fn_or_values: Callable[[np.ndarray], np.ndarray] | np.ndarray, *,
        lender_mode: Literal[
            "lender", "none", "largest_neighbor_fixed_degree"
        ] = "lender",
        noise_eps: float = 0.0, noise_seed: int = 79, exact_on_tiny: bool = False,
        legacy_limit: float = _LENDER_SEARCH_LIMIT, potential_scale_m: float = 1.0,
    ) -> LocalExtensionResult:
        """Extend a source to all filled leaves using local fit and lender rule."""
        rhs_cb = rhs_fn_or_values if callable(rhs_fn_or_values) else None
        if (
            self.mode == "normal_hybrid"
            and len(self._hybrid_sample_coords) > 0 and rhs_cb is None
        ):
            raise ValueError('mode="normal_hybrid" requires a callable rhs_fn')
        if self.oversample_cut_cells:
            f_flat = (
                self.sample_source_samples(
                    rhs_cb, noise_eps=noise_eps, noise_seed=noise_seed
                )
                if rhs_cb is not None
                else np.asarray(rhs_fn_or_values, float).reshape(-1)
            )
            if len(f_flat) != self.n_source_samples:
                raise ValueError(
                    f"oversample_cut_cells=True requires length "
                    f"{self.n_source_samples}, got {len(f_flat)}"
                )
            f_inner = f_flat[: self.n_inner * _NODES_PER_BOX].reshape(
                self.n_inner, _NODES_PER_BOX
            )
        else:
            f_act = (
                self.sample_source_nodes(
                    rhs_cb, noise_eps=noise_eps, noise_seed=noise_seed
                )
                if rhs_cb is not None
                else np.asarray(rhs_fn_or_values, float).reshape(
                    self.n_inner + self.n_cut, _NODES_PER_BOX
                )
            )
            f_flat, f_inner = f_act.reshape(-1), f_act[: self.n_inner]

        hyb_cut: dict[int, np.ndarray] = {}
        hyb_out: dict[int, np.ndarray] = {}
        h_degs: dict[int, int] = {}
        h_etas: dict[int, float] = {}
        if self.mode == "normal_hybrid" and len(self._hybrid_sample_coords) > 0:
            assert rhs_cb is not None
            f_col = np.asarray(rhs_cb(self._hybrid_sample_coords), float).reshape(-1)
            if noise_eps > 0.0:
                f_col = add_nodal_noise(f_col, noise_eps, noise_seed)
            cut_lo = self._active_lo[self.n_inner :]
            cut_in = self.active_inside[self.n_inner :]
            hyb_m = np.zeros((self.n_cut, _NODES_PER_BOX), dtype=bool)
            hyb_ids = [k for k, r in enumerate(self.normal_collars) if r is not None]
            hyb_m[hyb_ids] = cut_in[hyb_ids]
            f_cut_int = _sample_active_nodes(
                cut_lo, self.h, hyb_m, rhs_cb, noise_eps, noise_seed
            )
            hyb_cut, hyb_out, h_degs, h_etas, failed = evaluate_normal_hybrid_leaves(
                self.normal_collars, f_col, cut_lo, cut_in, f_cut_int,
                self.filled_lo[self.n_inner + self.n_cut :], self.outside_donors,
                self.h, outside_layer_width=self.outside_layer_width, tol=self.tol,
            )
            if failed:
                self._ensure_fallback_3d_fits(failed)
                if self.oversample_cut_cells:
                    f_flat = self.sample_source_samples(
                        rhs_cb, noise_eps=noise_eps, noise_seed=noise_seed
                    )

        fit_ids = [
            k for k in range(self.n_cut)
            if k not in hyb_cut and self.fits[k] is not None
        ]
        d_list, a_list, sig_a, sw_a, own_deg, own_eta, own_drop = (
            _solve_cut_fits_common(self.fits, f_flat, fit_ids, self._workers)
        )
        for kh, dh in h_degs.items():
            own_deg[kh], own_eta[kh] = dh, h_etas[kh]

        chosen_lender = np.arange(self.n_cut, dtype=np.int64)
        chosen_degree, lender_cost = own_deg.copy(), np.full(self.n_cut, math.inf)
        if lender_mode == "lender":
            for k in (int(kr) for kr in self.tiny_indices):
                reach = self.reach_by_tiny[k]
                if len(reach.candidate_lenders) > 0:
                    chosen_lender[k], chosen_degree[k], lender_cost[k] = (
                        select_lender_and_degree(reach, a_list, sig_a, sw_a)
                    )
        elif lender_mode == "largest_neighbor_fixed_degree":
            cut_ijk = self._active_ijk[self.n_inner :]
            for k in range(self.n_cut):
                if self.shares[k] < legacy_limit or self.fits[k] is None:
                    nbrs = [
                        int(j) for j in self.neighbor_cuts[k]
                        if self.fits[int(j)] is not None
                    ]
                    if nbrs:
                        fn = [
                            j for j in nbrs
                            if int(np.sum(np.abs(cut_ijk[j] - cut_ijk[k]))) == 1
                        ]
                        bj = max(fn or nbrs, key=lambda j: (self.volumes[j], -j))
                        chosen_lender[k], chosen_degree[k] = bj, own_deg[bj]
        elif lender_mode != "none":
            raise ValueError(f"unsupported lender_mode {lender_mode!r}")

        density = np.zeros((self.n_filled, _NODES_PER_BOX), dtype=np.float64)
        density[: self.n_inner] = f_inner
        n_corr = _fill_layer_density(
            density, self.n_inner, self.n_cut, self.layer_donor_cut, self.fits,
            d_list, chosen_lender, chosen_degree, self.filled_lo, self.filled_h,
            hyb_cut=hyb_cut, hyb_out=hyb_out,
        )
        if exact_on_tiny:
            if rhs_cb is None:
                raise ValueError("exact_on_tiny=True requires a callable rhs_fn")
            tiny_m = self.shares < self.lender_search_limit
            for off, dk in enumerate(self.layer_donor_cut):
                if tiny_m[int(dk)]:
                    lo_o = self.filled_lo[self.n_inner + off][None, :]
                    p_off = lo_o + self.h * _BOX_NODES
                    density[self.n_inner + off] = np.asarray(
                        rhs_cb(p_off), float
                    ).reshape(_NODES_PER_BOX)

        leaf_eta = own_eta + own_drop
        eta_abs = max(
            float(np.max(leaf_eta)) if len(leaf_eta) else 0.0,
            _estimate_inner_leaf_eta(density[: self.n_inner], self.h),
        )
        diag = self._build_diagnostics(
            density, chosen_lender, chosen_degree, d_list, a_list, sig_a, own_deg,
            own_eta, lender_cost, leaf_eta, f_flat, lender_mode, potential_scale_m,
            n_corr, len(hyb_cut),
        )
        nodes_f = (
            self.filled_lo[:, None, :] + self.h * _BOX_NODES[None, :, :]
        ).reshape(-1, 3)
        return LocalExtensionResult(
            density, self.filled_lo.copy(), self.filled_h.copy(),
            self.filled_ijk.copy(), nodes_f, chosen_lender, chosen_degree,
            leaf_eta, eta_abs, diag,
        )

    def _build_diagnostics(
        self, density: np.ndarray, chosen_lender: np.ndarray,
        chosen_degree: np.ndarray, d_list: list[np.ndarray | None],
        a_list: list[np.ndarray | None], sig_a: np.ndarray, own_deg: np.ndarray,
        own_eta: np.ndarray, lender_cost: np.ndarray, leaf_eta: np.ndarray,
        f_flat: np.ndarray, lender_mode: str, potential_scale_m: float,
        n_corr: int, n_hyb: int,
    ) -> ExtensionDiagnostics:
        m_ref = max(float(potential_scale_m), 1e-30)
        b_mask = chosen_lender != np.arange(self.n_cut)
        n_b = int(np.sum(b_mask))
        max_b = max_jh2 = b_met = 0.0
        if lender_mode != "none" and n_b > 0:
            for k in (int(kr) for kr in np.flatnonzero(b_mask)):
                fk, dk, own_b = self.fits[k], d_list[k], math.inf
                if fk is not None and dk is not None:
                    f_own = fk.eval_stored_leaf_nodes(
                        fk.truncated_coefficients(dk, int(own_deg[k])),
                        apply_correction=True,
                    )
                    if len(fk.piece.points):
                        dn = _interp_leaf_nodes_to_points(
                            density[self.n_inner + k] - f_own,
                            self._active_lo[self.n_inner + k], self.h,
                            fk.piece.points,
                        )
                        l2_d = fk.w_k * float(
                            np.linalg.norm(np.sqrt(fk.piece.weights) * dn)
                        )
                    else:
                        l2_d = 0.0
                    own_b = float(own_eta[k]) + l2_d
                if math.isfinite(est_k := min(own_b, float(lender_cost[k]))):
                    max_b = max(max_b, est_k)
            bf = np.zeros(self.n_filled, dtype=bool)
            bf[self.n_inner :] = b_mask[self.layer_donor_cut]
            fidx = FaceJumpIndex(self.filled_ijk, self.filled_lo, self.h)
            bf_ids = np.flatnonzero((fidx.left >= 0) & (fidx.right >= 0))
            if len(bf_ids) and len(
                cf := bf_ids[bf[fidx.left[bf_ids]] | bf[fidx.right[bf_ids]]]
            ):
                c_dep = self.surface.find_foot_points(
                    fidx.centers[cf], sample_spacing=self.sample_spacing
                ).depth
                if len(nf := cf[np.abs(c_dep) <= 1.5 * self.h]):
                    pd = self.surface.find_foot_points(
                        fidx.face_points(nf).reshape(-1, 3),
                        sample_spacing=self.sample_spacing,
                    ).depth.reshape(len(nf), 64)
                    wt = _rho_bernstein(np.abs(pd) / self.h) ** -16.0
                    max_jh2 = float(np.max(fidx.jumps(density, nf) * wt)) * (
                        self.h * self.h
                    )
            b_met = max_b + 1e-4 * max_jh2
        max_sp = _max_sprime_used(self.fits, chosen_lender, chosen_degree)
        f_sc = max(float(np.max(np.abs(f_flat))) if len(f_flat) else 0.0, 1e-30)
        unres = any(
            max(float(ak[fk.degree]), float(ak[fk.degree - 1]))
            > max(
                1e-6 * max(float(ak[0]), float(ak[1]), 1e-300),
                16.0 * sig_a[k] ** 2,
            )
            for k in range(self.n_cut)
            if (ak := a_list[k]) is not None
            and (fk := self.fits[k]) is not None and fk.degree >= 3
        )
        geo_flag = any(
            ((fk := self.fits[k]) is None or fk.leaf_geo)
            and self.normal_collars[k] is None
            for k in range(self.n_cut)
        )
        return ExtensionDiagnostics(
            bool(np.any(leaf_eta > 1e-8 * m_ref)),
            lender_mode != "none" and n_b > 0 and b_met > 1e-8 * m_ref,
            geo_flag, max_sp > _MAX_NOISE_GAIN, bool(np.any(sig_a > 1e-4 * f_sc)),
            unres, float(np.max(leaf_eta)) if len(leaf_eta) else 0.0,
            b_met, max_jh2, max_sp, len(self.tiny_indices), n_b, n_corr, n_hyb,
        )

    def _ensure_fallback_3d_fits(self, cut_indices: Sequence[int]) -> None:
        missing = [int(k) for k in cut_indices if self.fits[int(k)] is None]
        if not missing:
            return
        if self.oversample_cut_cells:
            unbuilt = [
                k for k in sorted(_collect_r3_neighborhood_impl(self, missing))
                if self._cut_sample_ends[k] <= self._cut_sample_starts[k]
            ]
            if unbuilt:
                chunks, cur = [], len(self._cut_sample_coords)
                for ku, pu in _sample_r3_for_cuts(self, unbuilt, workers=1):
                    self._cut_sample_starts[ku], cur = cur, cur + len(pu)
                    self._cut_sample_ends[ku] = cur
                    if len(pu):
                        chunks.append(pu)
                if chunks:
                    self._cut_sample_coords = (
                        np.concatenate([self._cut_sample_coords, *chunks])
                        if len(self._cut_sample_coords) else np.concatenate(chunks)
                    )
                self.n_source_samples = (
                    self.n_inner * _NODES_PER_BOX + len(self._cut_sample_coords)
                )
        min_p = (
            _OVERSAMPLED_MIN_PIECE_POINTS
            if (self.oversample_cut_cells and self.allow_nodal_correction) else None
        )
        for k in missing:
            pk = self.pieces[k]
            if min_p is not None and pk.volume > 0.0 and len(pk.points) < min_p:
                pk = self._piece_for_cut(k, 6, min_p)
                self.pieces[k] = pk
            self.fits[k] = self._fit_one_cut_from_piece(k, pk)
