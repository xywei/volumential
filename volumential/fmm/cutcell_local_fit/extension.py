# SPDX-License-Identifier: MIT
"""Tiny-leaf lender rule and uniform-grid curved-cell local extension.

Evaluates geometry-only reach numbers for tiny cut leaves, chooses the
neighbor lender and truncation degree at the borrowing leaf, and performs
uniform-grid curved-cell local polynomial source extension with diagnostic
monitoring.
"""

from __future__ import annotations

import math
import pathlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np

from volumential.fmm.cutcell_local_fit._extension_setup import (
    LenderReachData,
    _build_cut_cell_r3_samples_impl,
    _build_cut_neighbors_impl,
    _build_outside_layer_impl,
    _classify_uniform_grid,
    _collect_r3_neighborhood_impl,
    _compute_lender_reach,  # noqa: F401
    _connected_inside_nodes_impl,
    _connected_oversampled_samples_impl,
    _grid_flat_key,
    _precompute_tiny_reach_impl,
    select_lender_and_degree,
)
from volumential.fmm.cutcell_local_fit._normal_hybrid import (
    NormalCollarRecord,
    build_normal_collar_records,
    compute_sample_normals,
    evaluate_normal_hybrid_leaves,
    fast_inside_indicator,
    load_extension_geometry,
    save_extension_geometry,
)
from volumential.fmm.cutcell_local_fit.basis import (
    _LENDER_SEARCH_LIMIT,
    _MAX_NOISE_GAIN,
    _OVERSAMPLED_M_CALL,
    _OVERSAMPLED_MIN_PIECE_POINTS,
    _estimate_inner_leaf_eta,
    _eval_poly_on_leaf_nodes,
    _interp_leaf_nodes_to_points,
    _rho_bernstein,
    roberts_r3_sequence,
    select_order_adaptive_params,
)
from volumential.fmm.cutcell_local_fit.benchmarks import add_nodal_noise
from volumential.fmm.cutcell_local_fit.local_fit import (
    CutCellFitRecord,
    CutPieceGeometry,
    _fit_single_cut_leaf,
    compute_cut_piece,
    select_ordinary_leaf_degree,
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
        return (
            self.leaf_eta_flag
            or self.borrow_flag
            or self.leaf_geo_flag
            or self.sprime_flag
            or self.noisy_flag
            or self.unresolved_flag
        )


@dataclass(frozen=True)
class LocalExtensionResult:
    """Output of :meth:`LocalCutCellExtension.extend`."""

    #: Nodal density on all filled leaves (inner, cut, outside layer), shape
    #: ``(n_filled, 512)``.
    density_filled: np.ndarray
    #: Lower corners of all filled leaves, shape ``(n_filled, 3)``.
    leaf_lower: np.ndarray
    #: Side length of every filled leaf, shape ``(n_filled,)``.
    leaf_h: np.ndarray
    #: Integer grid coordinates ``(ix, iy, iz)`` of all filled leaves, shape
    #: ``(n_filled, 3)``.
    leaf_grid_ijk: np.ndarray
    #: Flattened 3D coordinates of all filled-leaf Gauss nodes, shape ``(n_filled *
    #: 512, 3)``.
    nodes_filled: np.ndarray
    #: Chosen lender cut-leaf index per cut leaf, shape ``(n_cut,)``.
    chosen_lender: np.ndarray
    #: Chosen truncation degree per cut leaf, shape ``(n_cut,)``.
    chosen_degree: np.ndarray
    #: Absolute leaf error estimate ``eta + dropped`` per cut leaf, shape
    #: ``(n_cut,)``.
    leaf_eta_total: np.ndarray
    #: Global absolute source error estimate ``eta_abs`` across all leaves.
    eta_abs: float
    #: Diagnostic flags and summary statistics (Section 8.2).
    diagnostics: ExtensionDiagnostics


class LocalCutCellExtension:
    """Uniform-grid curved-cell local polynomial extension with tiny-leaf lender
    rule.

    Performs the geometry-only setup once per smooth body and uniform grid
    resolution ``N`` on ``[-1, 1]^3`` (leaf side ``h = 2 / N``), and then
    extends arbitrary clean or noisy sources ``f`` rapidly via :meth:`extend`.
    """

    def __init__(
        self,
        surface: ParametricSurface3D,
        n_per_axis: int = 16,
        *,
        outside_layer_width: float = 1.75,
        lender_search_limit: float = _LENDER_SEARCH_LIMIT,
        margin: int = 2,
        piece_gauss_order: int = 6,
        enforce_sprime_on_select: bool = False,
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
        self.mode: Literal["local_fit", "normal_hybrid"] = mode
        self.tol: float | None = None if tol is None else float(tol)
        if self.tol is not None:
            auto_deg, auto_m, auto_corr = select_order_adaptive_params(self.tol)
            self.max_degree: int | None = auto_deg
            self.allow_nodal_correction: bool = auto_corr
        else:
            auto_m = _OVERSAMPLED_M_CALL
            self.max_degree = None
            self.allow_nodal_correction = True

        resolved_oversample = (
            (self.tol is not None or mode == "normal_hybrid")
            if oversample_cut_cells is None
            else bool(oversample_cut_cells)
        )
        resolved_samples = (
            auto_m if cut_cell_samples is None else int(cut_cell_samples)
        )
        if resolved_samples <= 0:
            raise ValueError("cut_cell_samples must be positive")

        self.surface = surface
        self.n_per_axis = int(n_per_axis)
        self.h = 2.0 / float(self.n_per_axis)
        self.origin = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
        self.margin = int(margin)
        self.outside_layer_width = float(outside_layer_width)
        self.lender_search_limit = float(lender_search_limit)
        self.oversample_cut_cells = resolved_oversample
        self.cut_cell_samples = resolved_samples
        self.connected_sample_mode: Literal["lattice", "graph"] = (
            connected_sample_mode
        )
        self._workers = max(1, int(workers))
        self._enforce_sprime_on_select = bool(enforce_sprime_on_select)
        self.sample_spacing = 0.15 * self.h
        self.surface.ensure_samples(self.sample_spacing)
        self._sample_normals = compute_sample_normals(
            self.surface, self.sample_spacing
        )

        # 1. Classify leaves on [-1 - margin*h, 1 + margin*h]^3
        self._grid_n = self.n_per_axis + 2 * self.margin
        (
            all_ijk,
            all_lo,
            cls,
            center_depth,
            self.body_scale,
            self.inner_grid_ids,
            self.cut_grid_ids,
            self._grid_to_active,
            self._active_ijk,
            self._active_lo,
            self.active_inside,
        ) = _classify_uniform_grid(
            self.surface,
            self.n_per_axis,
            self.margin,
            self.h,
            self.origin,
            self.sample_spacing,
            self._sample_normals,
        )
        self.n_inner = len(self.inner_grid_ids)
        self.n_cut = len(self.cut_grid_ids)

        # 1b. Optional Roberts R_3 cut-cell samples and Tier-2 normal collars
        self._cut_sample_coords = np.zeros((0, 3), dtype=np.float64)
        self._cut_sample_offsets = np.zeros(self.n_cut + 1, dtype=np.int64)
        self._cut_sample_starts = np.zeros(self.n_cut, dtype=np.int64)
        self._cut_sample_ends = np.zeros(self.n_cut, dtype=np.int64)
        self._hybrid_sample_coords = np.zeros((0, 3), dtype=np.float64)
        self.normal_collars: list[NormalCollarRecord | None] = [None] * self.n_cut

        min_pts_over = (
            _OVERSAMPLED_MIN_PIECE_POINTS
            if (self.oversample_cut_cells and self.allow_nodal_correction)
            else None
        )
        base_piece_order = (
            max(int(piece_gauss_order), 6)
            if (self.oversample_cut_cells and self.mode == "local_fit")
            else int(piece_gauss_order)
        )

        if self.mode == "normal_hybrid":
            # Lightweight pieces first (n_gauss=3) to screen smooth collar cells
            hybrid_piece_order = min(base_piece_order, 3)

            def _build_light_piece(k: int) -> CutPieceGeometry:
                return compute_cut_piece(
                    self.surface,
                    self._active_lo[self.n_inner + k],
                    self.h,
                    n_gauss=hybrid_piece_order,
                    sample_spacing=self.sample_spacing,
                    sample_normals=self._sample_normals,
                )

            if self._workers > 1 and self.n_cut > 4:
                with ThreadPoolExecutor(max_workers=self._workers) as pool:
                    self.pieces = list(
                        pool.map(_build_light_piece, range(self.n_cut))
                    )
            else:
                self.pieces = [_build_light_piece(k) for k in range(self.n_cut)]

            self.normal_collars, self._hybrid_sample_coords = (
                build_normal_collar_records(
                    self.surface,
                    self.pieces,
                    self._active_lo[self.n_inner :],
                    self.active_inside[self.n_inner :],
                    self.h,
                    sample_spacing=self.sample_spacing,
                    sample_normals=self._sample_normals,
                    lender_search_limit=self.lender_search_limit,
                    tol=self.tol,
                )
            )
            fallback_cuts = [
                k for k in range(self.n_cut) if self.normal_collars[k] is None
            ]
            # Build R_3 samples ONLY for fallback cells and their cut neighbors
            if self.oversample_cut_cells and fallback_cuts:
                need_r3 = self._collect_r3_neighborhood(fallback_cuts)
                self._cut_sample_coords, self._cut_sample_offsets = (
                    self._build_cut_cell_r3_samples(
                        workers=self._workers, cut_subset=need_r3
                    )
                )
                self._cut_sample_starts = self._cut_sample_offsets[:-1].copy()
                self._cut_sample_ends = self._cut_sample_offsets[1:].copy()
            self.fits: list[CutCellFitRecord | None] = [None] * self.n_cut
            if fallback_cuts:

                def _fit_fallback_one(
                    k: int,
                ) -> tuple[int, CutPieceGeometry, CutCellFitRecord | None]:
                    piece_k = self.pieces[k]
                    if (
                        self.oversample_cut_cells
                        and piece_k.volume > 0.0
                        and min_pts_over is not None
                        and len(piece_k.points) < min_pts_over
                    ):
                        piece_k = compute_cut_piece(
                            self.surface,
                            self._active_lo[self.n_inner + k],
                            self.h,
                            n_gauss=max(base_piece_order, 6),
                            sample_spacing=self.sample_spacing,
                            min_points=min_pts_over,
                            sample_normals=self._sample_normals,
                        )
                    fit_k = self._fit_one_cut_from_piece(k, piece_k)
                    return k, piece_k, fit_k

                if self._workers > 1 and len(fallback_cuts) > 4:
                    with ThreadPoolExecutor(max_workers=self._workers) as pool:
                        fb_res = list(pool.map(_fit_fallback_one, fallback_cuts))
                else:
                    fb_res = [_fit_fallback_one(k) for k in fallback_cuts]
                for k_fb, piece_fb, fit_fb in fb_res:
                    self.pieces[k_fb] = piece_fb
                    self.fits[k_fb] = fit_fb
        else:
            if self.oversample_cut_cells and self.n_cut > 0:
                self._cut_sample_coords, self._cut_sample_offsets = (
                    self._build_cut_cell_r3_samples(workers=self._workers)
                )
                self._cut_sample_starts = self._cut_sample_offsets[:-1].copy()
                self._cut_sample_ends = self._cut_sample_offsets[1:].copy()

            def _build_one_cut(
                k: int,
            ) -> tuple[CutPieceGeometry, CutCellFitRecord | None]:
                lo_k = self._active_lo[self.n_inner + k]
                piece = compute_cut_piece(
                    self.surface,
                    lo_k,
                    self.h,
                    n_gauss=base_piece_order,
                    sample_spacing=self.sample_spacing,
                    min_points=min_pts_over,
                    sample_normals=self._sample_normals,
                )
                fit_k = self._fit_one_cut_from_piece(k, piece)
                return piece, fit_k

            if self._workers > 1 and self.n_cut > 4:
                with ThreadPoolExecutor(max_workers=self._workers) as pool:
                    built = list(pool.map(_build_one_cut, range(self.n_cut)))
            else:
                built = [_build_one_cut(k) for k in range(self.n_cut)]

            self.pieces = [item[0] for item in built]
            self.fits = [item[1] for item in built]

        self.n_source_samples = (
            self.n_inner * _NODES_PER_BOX + len(self._cut_sample_coords)
            if self.oversample_cut_cells
            else (self.n_inner + self.n_cut) * _NODES_PER_BOX
        )
        self.shares = np.array([p.share for p in self.pieces], dtype=np.float64)
        self.volumes = np.array([p.volume for p in self.pieces], dtype=np.float64)

        # 3. Build outside layer (Section 5)
        self.outside_grid_ids, self.outside_donors = self._build_outside_layer(
            all_ijk, all_lo, cls, center_depth
        )
        self.n_outside = len(self.outside_grid_ids)
        self.n_filled = self.n_inner + self.n_cut + self.n_outside

        self.filled_ijk = np.concatenate(
            [self._active_ijk, all_ijk[self.outside_grid_ids]], axis=0
        )
        self.filled_lo = np.concatenate(
            [self._active_lo, all_lo[self.outside_grid_ids]], axis=0
        )
        del all_ijk, all_lo, cls, center_depth
        self.filled_h = np.full(self.n_filled, self.h, dtype=np.float64)
        # Donor cut-leaf index for every cut and outside-layer leaf
        self.layer_donor_cut = np.concatenate(
            [np.arange(self.n_cut, dtype=np.int64), self.outside_donors], axis=0
        )

        # 4. Precompute 26-neighbor cut-leaf lists & geometry-only lender reach for
        # tiny leaves
        self.tiny_indices = np.flatnonzero(
            (self.shares < self.lender_search_limit)
            | np.array(
                [
                    (self.fits[k] is None) and (self.normal_collars[k] is None)
                    for k in range(self.n_cut)
                ],
                dtype=bool,
            )
        )
        self.neighbor_cuts: list[np.ndarray] = self._build_cut_neighbors()
        self.reach_by_tiny: dict[int, LenderReachData] = (
            self._precompute_tiny_reach()
        )

    def _fit_one_cut_from_piece(
        self, k: int, piece: CutPieceGeometry
    ) -> CutCellFitRecord | None:
        """Fit a single 3D local polynomial record for cut leaf *k*."""
        lo_k = self._active_lo[self.n_inner + k]
        out_mask = ~self.active_inside[self.n_inner + k]
        out_nodes = lo_k[None, :] + self.h * _BOX_NODES[out_mask]

        def _query_nodes(
            b_lo: np.ndarray,
            b_hi: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            if self.oversample_cut_cells:
                return self._connected_oversampled_samples(k, piece, b_lo, b_hi)
            return self._connected_inside_nodes(k, piece, b_lo, b_hi)

        return _fit_single_cut_leaf(
            k,
            piece,
            _query_nodes,
            out_nodes,
            self.body_scale,
            enforce_sprime_on_select=self._enforce_sprime_on_select,
            oversampled=self.oversample_cut_cells,
            max_degree=self.max_degree,
            allow_nodal_correction=self.allow_nodal_correction,
            target_tol=self.tol,
        )

    def _collect_r3_neighborhood(self, cut_indices: Sequence[int]) -> set[int]:
        """Return cut-leaf indices within Chebyshev distance 2 of *cut_indices*."""
        return _collect_r3_neighborhood_impl(
            cut_indices,
            self.cut_grid_ids,
            self._active_ijk[self.n_inner :],
            self._grid_n,
            self.margin,
            self.n_per_axis,
        )

    def save_geometry(
        self, path: str | pathlib.Path, *, compressed: bool = False
    ) -> pathlib.Path:
        """Save all geometry-only precomputation to *path* (``.npz``)."""
        return save_extension_geometry(self, path, compressed=compressed)

    @classmethod
    def load_geometry(
        cls,
        path: str | pathlib.Path,
        surface: ParametricSurface3D,
        *,
        workers: int = 1,
    ) -> LocalCutCellExtension:
        """Reload a geometry-only extension saved by :meth:`save_geometry`."""
        return load_extension_geometry(path, surface, workers=workers)

    def _key(self, ijk: np.ndarray) -> np.ndarray:
        """Convert integer cell coordinates ``(..., 3)`` to flat grid index."""
        return _grid_flat_key(ijk, self.margin, self._grid_n)

    def _build_cut_cell_r3_samples(
        self,
        *,
        workers: int = 1,
        cut_subset: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate interior Roberts ``R_3`` sample points for cut leaves."""
        return _build_cut_cell_r3_samples_impl(
            self.surface,
            self._active_lo[self.n_inner :],
            self.h,
            self.cut_cell_samples,
            self.sample_spacing,
            self._sample_normals,
            workers=workers,
            cut_subset=cut_subset,
        )

    def _connected_oversampled_samples(
        self,
        cut_idx: int,
        piece: CutPieceGeometry,
        box_lo: np.ndarray,
        box_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Collect connected interior samples (inner Gauss nodes + cut ``R_3``
        points) inside ``[box_lo, box_hi]``.
        """
        return _connected_oversampled_samples_impl(
            cut_idx,
            piece,
            box_lo,
            box_hi,
            origin=self.origin,
            h=self.h,
            margin=self.margin,
            n_per_axis=self.n_per_axis,
            grid_n=self._grid_n,
            n_inner=self.n_inner,
            grid_to_active=self._grid_to_active,
            active_lo=self._active_lo,
            active_inside=self.active_inside,
            cut_sample_coords=self._cut_sample_coords,
            cut_sample_starts=self._cut_sample_starts,
            cut_sample_ends=self._cut_sample_ends,
            surface=self.surface,
            sample_spacing=self.sample_spacing,
            sample_normals=self._sample_normals,
            connected_sample_mode=self.connected_sample_mode,
        )

    def _connected_inside_nodes(
        self,
        cut_idx: int,
        piece: CutPieceGeometry,
        box_lo: np.ndarray,
        box_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Collect inside Gauss nodes in ``[box_lo, box_hi]`` linked to *piece*."""
        return _connected_inside_nodes_impl(
            cut_idx,
            piece,
            box_lo,
            box_hi,
            origin=self.origin,
            h=self.h,
            margin=self.margin,
            n_per_axis=self.n_per_axis,
            grid_n=self._grid_n,
            n_inner=self.n_inner,
            grid_to_active=self._grid_to_active,
            active_inside=self.active_inside,
        )

    def _build_outside_layer(
        self,
        all_ijk: np.ndarray,
        all_lo: np.ndarray,
        cls: np.ndarray,
        center_depth: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select outside-layer leaves and assign each to a donor cut leaf (Section
        5).
        """
        return _build_outside_layer_impl(
            self.surface,
            all_ijk,
            all_lo,
            cls,
            center_depth,
            origin=self.origin,
            h=self.h,
            margin=self.margin,
            n_per_axis=self.n_per_axis,
            grid_n=self._grid_n,
            outside_layer_width=self.outside_layer_width,
            sample_spacing=self.sample_spacing,
            cut_grid_ids=self.cut_grid_ids,
            cut_lo=self._active_lo[self.n_inner :],
            volumes=self.volumes,
        )

    def _build_cut_neighbors(self) -> list[np.ndarray]:
        """Return sorted 26-neighbor cut-leaf indices for every cut leaf."""
        return _build_cut_neighbors_impl(
            self.cut_grid_ids,
            self._active_ijk[self.n_inner :],
            grid_n=self._grid_n,
            margin=self.margin,
            n_per_axis=self.n_per_axis,
        )

    def _precompute_tiny_reach(self) -> dict[int, LenderReachData]:
        """Precompute reach arrays for every tiny leaf (``share < L_s``)."""
        return _precompute_tiny_reach_impl(
            self.surface,
            self.tiny_indices,
            self.layer_donor_cut,
            self.filled_lo,
            self._active_lo,
            self.n_inner,
            self.h,
            self.sample_spacing,
            self.pieces,
            self.fits,
            self.neighbor_cuts,
        )

    @property
    def source_sample_coords(self) -> np.ndarray:
        """Return 3D coordinates of all source samples used by :meth:`extend`.

        When ``oversample_cut_cells`` is ``True``, returns the concatenated
        inner-leaf Gauss nodes followed by all interior cut-cell ``R_3``
        samples, shape ``(n_source_samples, 3)``. Otherwise returns all
        active-leaf (inner then cut) ``8^3`` Gauss node coordinates.
        """
        if self.oversample_cut_cells:
            inner_pts = (
                self._active_lo[: self.n_inner, None, :]
                + self.h * _BOX_NODES[None, :, :]
            ).reshape(-1, 3)
            if len(self._cut_sample_coords) == 0:
                return inner_pts
            return np.concatenate([inner_pts, self._cut_sample_coords], axis=0)
        return (
            self._active_lo[:, None, :] + self.h * _BOX_NODES[None, :, :]
        ).reshape(-1, 3)

    def sample_source_samples(
        self,
        rhs_fn: Callable[[np.ndarray], np.ndarray],
        *,
        noise_eps: float = 0.0,
        noise_seed: int = 79,
    ) -> np.ndarray:
        """Evaluate *rhs_fn* on all oversampled source points with optional noise.

        Evaluates *rhs_fn* at every inner-leaf Gauss node and every interior
        cut-cell ``R_3`` sample point in a single vectorized call.
        """
        coords = self.source_sample_coords
        vals = np.asarray(rhs_fn(coords), dtype=np.float64).reshape(-1)
        if noise_eps > 0.0:
            vals = add_nodal_noise(vals, noise_eps, noise_seed)
        return vals

    def sample_source_nodes(
        self,
        rhs_fn: Callable[[np.ndarray], np.ndarray],
        *,
        noise_eps: float = 0.0,
        noise_seed: int = 79,
    ) -> np.ndarray:
        """Evaluate *rhs_fn* on all interior nodes (inner then cut) with optional
        noise.
        """
        n_act = self.n_inner + self.n_cut
        f_act = np.zeros((n_act, _NODES_PER_BOX), dtype=np.float64)
        coords_act = (
            self._active_lo[:, None, :] + self.h * _BOX_NODES[None, :, :]
        ).reshape(-1, 3)
        in_flat = self.active_inside.reshape(-1)
        f_in = np.asarray(rhs_fn(coords_act[in_flat]), dtype=np.float64).reshape(-1)
        if noise_eps > 0.0:
            f_in = add_nodal_noise(f_in, noise_eps, noise_seed)
        f_act.reshape(-1)[in_flat] = f_in
        return f_act

    def extend(
        self,
        rhs_fn_or_values: Callable[[np.ndarray], np.ndarray] | np.ndarray,
        *,
        lender_mode: Literal[
            "lender", "none", "largest_neighbor_fixed_degree"
        ] = "lender",
        noise_eps: float = 0.0,
        noise_seed: int = 79,
        exact_on_tiny: bool = False,
        legacy_limit: float = _LENDER_SEARCH_LIMIT,
        potential_scale_m: float = 1.0,
    ) -> LocalExtensionResult:
        """Extend a source to all filled leaves using the local fit and lender rule.

        Parameters
        ----------
        rhs_fn_or_values:
            Either a callable ``f(x)`` taking ``(m, 3)`` points or a pre-sampled
            array of shape ``(n_inner + n_cut, 512)`` holding interior node values.
        lender_mode:
            - ``"lender"`` (default): Section 4 tiny-leaf lender rule with
              degree chosen AT the borrowing leaf.
            - ``"none"``: negative control where every tiny leaf keeps its own fit.
            - ``"largest_neighbor_fixed_degree"``: older rule of Section 8.1
              where a leaf with share below *legacy_limit* adopts the polynomial
              and degree of its largest-volume neighbor cut leaf (face neighbors
              first).
        noise_eps:
            Relative Gaussian noise amplitude (Section 10.3) when *rhs_fn_or_values*
            is callable.
        noise_seed:
            Random seed for nodal noise (default ``79``).
        exact_on_tiny:
            If ``True`` (requires callable *rhs_fn_or_values*), replace density on
            tiny leaves (``share < L_s``) and their outside children with exact
            ``f`` values (reference benchmark).
        legacy_limit:
            Share threshold used only when
            ``lender_mode="largest_neighbor_fixed_degree"``.
        potential_scale_m:
            Reference potential scale :math:`M` for Section 8.2 diagnostic flags.

        Returns
        -------
        LocalExtensionResult
            Extended nodal density on all filled leaves, chosen lenders/degrees,
            leaf error estimates, and diagnostics.
        """
        if self.oversample_cut_cells:
            if callable(rhs_fn_or_values):
                rhs_callable: Callable[[np.ndarray], np.ndarray] | None = (
                    rhs_fn_or_values
                )
                f_flat = self.sample_source_samples(
                    rhs_fn_or_values, noise_eps=noise_eps, noise_seed=noise_seed
                )
            else:
                rhs_callable = None
                f_flat = np.asarray(rhs_fn_or_values, dtype=np.float64).reshape(-1)
                if len(f_flat) != self.n_source_samples:
                    raise ValueError(
                        "oversample_cut_cells=True requires a callable rhs_fn "
                        f"or a 1D sample array of length {self.n_source_samples}, "
                        f"got length {len(f_flat)}"
                    )
            f_inner = f_flat[: self.n_inner * _NODES_PER_BOX].reshape(
                self.n_inner, _NODES_PER_BOX
            )
        else:
            if callable(rhs_fn_or_values):
                rhs_callable = rhs_fn_or_values
                f_act = self.sample_source_nodes(
                    rhs_fn_or_values, noise_eps=noise_eps, noise_seed=noise_seed
                )
            else:
                rhs_callable = None
                f_act = np.asarray(rhs_fn_or_values, dtype=np.float64).reshape(
                    self.n_inner + self.n_cut, _NODES_PER_BOX
                )
            f_flat = f_act.reshape(-1)
            f_inner = f_act[: self.n_inner]

        # 1. Solve least-squares fit on every cut leaf that has an admissible box
        c_full_list: list[np.ndarray | None] = [None] * self.n_cut
        d_full_list: list[np.ndarray | None] = [None] * self.n_cut
        a_list: list[np.ndarray | None] = [None] * self.n_cut
        sig_arr = np.zeros(self.n_cut, dtype=np.float64)
        sw_arr = np.zeros(self.n_cut, dtype=np.float64)
        rms_arr = np.zeros(self.n_cut, dtype=np.float64)
        own_deg = np.full(self.n_cut, 3, dtype=np.int64)
        own_eta = np.zeros(self.n_cut, dtype=np.float64)
        own_dropped = np.zeros(self.n_cut, dtype=np.float64)

        # 1a. Tier-2 fast normal-collar evaluation on eligible smooth cut leaves
        hybrid_cut_dens: dict[int, np.ndarray] = {}
        hybrid_out_dens: dict[int, np.ndarray] = {}
        n_normal_hybrid = 0
        if self.mode == "normal_hybrid" and len(self._hybrid_sample_coords) > 0:
            if rhs_callable is None:
                raise ValueError('mode="normal_hybrid" requires a callable rhs_fn')
            f_col = np.asarray(
                rhs_callable(self._hybrid_sample_coords), dtype=np.float64
            ).reshape(-1)
            if noise_eps > 0.0:
                f_col = add_nodal_noise(f_col, noise_eps, noise_seed)
            # Sample exact interior Gauss nodes for normal-hybrid cut leaves
            cut_lo = self._active_lo[self.n_inner :]
            cut_in = self.active_inside[self.n_inner :]
            f_cut_int = np.zeros((self.n_cut, _NODES_PER_BOX), dtype=np.float64)
            hyb_cut_ids = [
                k for k, r in enumerate(self.normal_collars) if r is not None
            ]
            hyb_mask = np.zeros((self.n_cut, _NODES_PER_BOX), dtype=bool)
            hyb_mask[hyb_cut_ids] = cut_in[hyb_cut_ids]
            all_cut_pts = (
                cut_lo[:, None, :] + self.h * _BOX_NODES[None, :, :]
            ).reshape(-1, 3)
            in_flat_h = hyb_mask.reshape(-1)
            if in_flat_h.any():
                f_in_h = np.asarray(
                    rhs_callable(all_cut_pts[in_flat_h]), dtype=np.float64
                ).reshape(-1)
                if noise_eps > 0.0:
                    f_in_h = add_nodal_noise(f_in_h, noise_eps, noise_seed)
                f_cut_int.reshape(-1)[in_flat_h] = f_in_h

            (
                hybrid_cut_dens,
                hybrid_out_dens,
                hyb_degs,
                hyb_etas,
                failed_cuts,
            ) = evaluate_normal_hybrid_leaves(
                self.normal_collars,
                f_col,
                cut_lo,
                cut_in,
                f_cut_int,
                self.filled_lo[self.n_inner + self.n_cut :],
                self.outside_donors,
                self.h,
                outside_layer_width=self.outside_layer_width,
                tol=self.tol,
            )
            n_normal_hybrid = len(hybrid_cut_dens)
            for k_h, d_h in hyb_degs.items():
                own_deg[k_h] = d_h
                own_eta[k_h] = hyb_etas[k_h]
            # Lazy 3D fallback for any smooth cell that failed the off-node check
            if failed_cuts:
                self._ensure_fallback_3d_fits(failed_cuts)
                if self.oversample_cut_cells and rhs_callable is not None:
                    f_flat = self.sample_source_samples(
                        rhs_callable, noise_eps=noise_eps, noise_seed=noise_seed
                    )

        fit_cut_ids = [
            k
            for k in range(self.n_cut)
            if (k not in hybrid_cut_dens) and (self.fits[k] is not None)
        ]

        def _solve_one_fit(
            k: int,
        ) -> tuple[
            int,
            np.ndarray,
            np.ndarray,
            float,
            float,
            np.ndarray,
            float,
            int,
            float,
            float,
        ]:
            fk = self.fits[k]
            assert fk is not None
            c_k, d_k, sig_k, sw_k, a_k, rms_k = fk.solve_source(f_flat)
            deg_k, _, drop_k = select_ordinary_leaf_degree(fk, d_k, a_k, sig_k, sw_k)
            eta_k = fk.compute_eta(c_k, d_k, rms_k)
            return k, c_k, d_k, sig_k, sw_k, a_k, rms_k, deg_k, eta_k, drop_k

        if self._workers > 1 and len(fit_cut_ids) > 8:
            with ThreadPoolExecutor(max_workers=self._workers) as pool:
                solved = list(pool.map(_solve_one_fit, fit_cut_ids))
        else:
            solved = [_solve_one_fit(k) for k in fit_cut_ids]

        for k, c_k, d_k, sig_k, sw_k, a_k, rms_k, deg_k, eta_k, drop_k in solved:
            c_full_list[k] = c_k
            d_full_list[k] = d_k
            a_list[k] = a_k
            sig_arr[k] = sig_k
            sw_arr[k] = sw_k
            rms_arr[k] = rms_k
            own_deg[k] = deg_k
            own_eta[k] = eta_k
            own_dropped[k] = drop_k

        # 2. Choose (lender, degree) for every cut leaf
        chosen_lender = np.arange(self.n_cut, dtype=np.int64)
        chosen_degree = own_deg.copy()
        lender_cost = np.full(self.n_cut, math.inf, dtype=np.float64)

        if lender_mode == "lender":
            for k_raw in self.tiny_indices:
                k = int(k_raw)
                reach = self.reach_by_tiny[k]
                if len(reach.candidate_lenders) > 0:
                    j_sel, n_sel, c_sel = select_lender_and_degree(
                        reach, a_list, sig_arr, sw_arr
                    )
                    chosen_lender[k] = j_sel
                    chosen_degree[k] = n_sel
                    lender_cost[k] = c_sel
        elif lender_mode == "largest_neighbor_fixed_degree":
            cut_ijk = self._active_ijk[self.n_inner :]
            for k in range(self.n_cut):
                if self.shares[k] < legacy_limit or self.fits[k] is None:
                    nbrs = [
                        int(j)
                        for j in self.neighbor_cuts[k]
                        if self.fits[int(j)] is not None
                    ]
                    if not nbrs:
                        continue
                    face_nbrs = [
                        j
                        for j in nbrs
                        if int(np.sum(np.abs(cut_ijk[j] - cut_ijk[k]))) == 1
                    ]
                    pool = face_nbrs if face_nbrs else nbrs
                    best_j = max(pool, key=lambda j: (self.volumes[j], -j))
                    chosen_lender[k] = best_j
                    chosen_degree[k] = own_deg[best_j]
        elif lender_mode != "none":
            raise ValueError(f"unsupported lender_mode {lender_mode!r}")

        # 3. Evaluate polynomial density on cut leaves and outside-layer leaves
        density = np.zeros((self.n_filled, _NODES_PER_BOX), dtype=np.float64)
        density[: self.n_inner] = f_inner

        trunc_coeffs: list[np.ndarray | None] = [None] * self.n_cut
        for k in range(self.n_cut):
            j = int(chosen_lender[k])
            fj = self.fits[j]
            dj = d_full_list[j]
            if fj is None or dj is None:
                continue
            trunc_coeffs[k] = fj.truncated_coefficients(dj, int(chosen_degree[k]))

        n_corrected = 0
        for row_off, donor_k in enumerate(self.layer_donor_cut):
            k = int(donor_k)
            if row_off < self.n_cut and k in hybrid_cut_dens:
                density[self.n_inner + row_off] = hybrid_cut_dens[k]
                continue
            if row_off >= self.n_cut and (row_off - self.n_cut) in hybrid_out_dens:
                density[self.n_inner + row_off] = hybrid_out_dens[
                    row_off - self.n_cut
                ]
                continue
            j = int(chosen_lender[k])
            fj = self.fits[j]
            ck = trunc_coeffs[k]
            if fj is None or ck is None:
                continue
            lo_leaf = self.filled_lo[self.n_inner + row_off]
            # Apply K-fitted nodal correction ONLY to cut cells keeping their own
            # fit; outside-layer cells and borrowed tiny cells receive the plain
            # donor polynomial (Fryklund & Greengard 2023).
            if (
                row_off < self.n_cut
                and j == k
                and fj.node_correction_high is not None
            ):
                density[self.n_inner + row_off] = fj.eval_stored_leaf_nodes(
                    ck, apply_correction=True
                )
                n_corrected += 1
            else:
                density[self.n_inner + row_off] = _eval_poly_on_leaf_nodes(
                    ck, fj.degree, fj.box_lower, fj.box_upper, lo_leaf, self.h
                )

        if exact_on_tiny:
            if rhs_callable is None:
                raise ValueError("exact_on_tiny=True requires a callable rhs_fn")
            tiny_mask = self.shares < self.lender_search_limit
            for row_off, donor_k in enumerate(self.layer_donor_cut):
                if tiny_mask[int(donor_k)]:
                    lo_leaf = self.filled_lo[self.n_inner + row_off]
                    pts = lo_leaf[None, :] + self.h * _BOX_NODES
                    density[self.n_inner + row_off] = np.asarray(
                        rhs_callable(pts), dtype=np.float64
                    ).reshape(_NODES_PER_BOX)

        # 4. Compute Section 8.2 diagnostic flags and global eta_abs
        leaf_eta_total = own_eta + own_dropped
        # Inner leaf truncation error estimate from 8^3 Legendre tail
        inner_eta_max = _estimate_inner_leaf_eta(density[: self.n_inner], self.h)
        eta_abs = max(
            float(np.max(leaf_eta_total)) if len(leaf_eta_total) else 0.0,
            inner_eta_max,
        )
        m_ref = max(float(potential_scale_m), 1.0e-30)

        borrowed_mask = chosen_lender != np.arange(self.n_cut)
        n_borrowed = int(np.sum(borrowed_mask))
        max_borrow = 0.0
        max_jump_h2 = 0.0
        borrow_metric = 0.0

        if lender_mode != "none" and n_borrowed > 0:
            for k_raw in np.flatnonzero(borrowed_mask):
                k = int(k_raw)
                fk = self.fits[k]
                d_k = d_full_list[k]
                own_bound = math.inf
                if fk is not None and d_k is not None:
                    c_own = fk.truncated_coefficients(d_k, int(own_deg[k]))
                    lo_k = self._active_lo[self.n_inner + k]
                    f_own_nodes = fk.eval_stored_leaf_nodes(
                        c_own, apply_correction=True
                    )
                    diff_nodes = density[self.n_inner + k] - f_own_nodes
                    if len(fk.piece.points) > 0:
                        val_diff = _interp_leaf_nodes_to_points(
                            diff_nodes, lo_k, self.h, fk.piece.points
                        )
                        l2_diff = fk.w_k * float(
                            np.linalg.norm(np.sqrt(fk.piece.weights) * val_diff)
                        )
                    else:
                        l2_diff = 0.0
                    own_bound = float(own_eta[k]) + l2_diff
                est_k = min(own_bound, float(lender_cost[k]))
                if math.isfinite(est_k):
                    max_borrow = max(max_borrow, est_k)

            # Bernstein-weighted near-boundary face jumps incident to borrowed leaves
            borrowed_filled = np.zeros(self.n_filled, dtype=bool)
            borrowed_filled[self.n_inner :] = borrowed_mask[self.layer_donor_cut]
            face_idx = FaceJumpIndex(self.filled_ijk, self.filled_lo, self.h)
            if len(face_idx.axis) > 0:
                both_filled = (face_idx.left >= 0) & (face_idx.right >= 0)
                if both_filled.any():
                    bf_ids = np.flatnonzero(both_filled)
                    cand_faces = bf_ids[
                        borrowed_filled[face_idx.left[bf_ids]]
                        | borrowed_filled[face_idx.right[bf_ids]]
                    ]
                    if len(cand_faces) > 0:
                        c_depths = self.surface.find_foot_points(
                            face_idx.centers[cand_faces],
                            sample_spacing=self.sample_spacing,
                        ).depth
                        near_faces = cand_faces[np.abs(c_depths) <= 1.5 * self.h]
                        if len(near_faces) > 0:
                            f_pts = face_idx.face_points(near_faces)
                            pt_depths = self.surface.find_foot_points(
                                f_pts.reshape(-1, 3),
                                sample_spacing=self.sample_spacing,
                            ).depth.reshape(len(near_faces), 64)
                            decay = (
                                _rho_bernstein(np.abs(pt_depths) / self.h) ** -16.0
                            )
                            j_vals = face_idx.jumps(density, near_faces)
                            max_jump_h2 = float(np.max(j_vals * decay)) * (
                                self.h * self.h
                            )
            borrow_metric = max_borrow + 1.0e-4 * max_jump_h2

        max_sprime_used = 0.0
        for k in range(self.n_cut):
            j = int(chosen_lender[k])
            fj = self.fits[j]
            if fj is not None:
                max_sprime_used = max(
                    max_sprime_used, float(fj.s_prime_by_deg[int(chosen_degree[k])])
                )

        f_scale = max(float(np.max(np.abs(f_flat))) if len(f_flat) else 0.0, 1.0e-30)
        noisy_flag = bool(np.any(sig_arr > 1.0e-4 * f_scale))
        unresolved_flag = False
        for k in range(self.n_cut):
            ak = a_list[k]
            fk = self.fits[k]
            if ak is not None and fk is not None and fk.degree >= 3:
                top_e = max(float(ak[fk.degree]), float(ak[fk.degree - 1]))
                low_e = max(float(ak[0]), float(ak[1]), 1.0e-300)
                if top_e > 1.0e-6 * low_e and top_e > 16.0 * sig_arr[k] * sig_arr[k]:
                    unresolved_flag = True
                    break

        diag = ExtensionDiagnostics(
            leaf_eta_flag=bool(np.any(leaf_eta_total > 1.0e-8 * m_ref)),
            borrow_flag=(
                lender_mode != "none"
                and n_borrowed > 0
                and borrow_metric > 1.0e-8 * m_ref
            ),
            leaf_geo_flag=any(
                ((fk := self.fits[k]) is None or fk.leaf_geo)
                and self.normal_collars[k] is None
                for k in range(self.n_cut)
            ),
            sprime_flag=max_sprime_used > _MAX_NOISE_GAIN,
            noisy_flag=noisy_flag,
            unresolved_flag=unresolved_flag,
            max_leaf_eta=float(np.max(leaf_eta_total))
            if len(leaf_eta_total)
            else 0.0,
            max_borrow_metric=borrow_metric,
            max_near_face_jump_h2=max_jump_h2,
            max_sprime_used=max_sprime_used,
            n_tiny_leaves=len(self.tiny_indices),
            n_borrowed_leaves=n_borrowed,
            n_corrected_leaves=n_corrected,
            n_normal_hybrid_leaves=n_normal_hybrid,
        )

        nodes_filled = (
            self.filled_lo[:, None, :] + self.h * _BOX_NODES[None, :, :]
        ).reshape(-1, 3)

        return LocalExtensionResult(
            density_filled=density,
            leaf_lower=self.filled_lo.copy(),
            leaf_h=self.filled_h.copy(),
            leaf_grid_ijk=self.filled_ijk.copy(),
            nodes_filled=nodes_filled,
            chosen_lender=chosen_lender,
            chosen_degree=chosen_degree,
            leaf_eta_total=leaf_eta_total,
            eta_abs=eta_abs,
            diagnostics=diag,
        )

    def _ensure_fallback_3d_fits(self, cut_indices: Sequence[int]) -> None:
        """Lazily build 3D oversampled fits for normal-hybrid cells that failed
        the runtime off-node residual check.
        """
        missing = [int(k) for k in cut_indices if self.fits[int(k)] is None]
        if not missing:
            return
        if self.oversample_cut_cells:
            need = self._collect_r3_neighborhood(missing)
            unbuilt = [
                k
                for k in sorted(need)
                if self._cut_sample_ends[k] <= self._cut_sample_starts[k]
            ]
            if unbuilt:
                r3_unit = roberts_r3_sequence(self.cut_cell_samples)
                cut_lo = self._active_lo[self.n_inner :]
                new_chunks: list[np.ndarray] = []
                cur = len(self._cut_sample_coords)
                for k_u in unbuilt:
                    cand = cut_lo[k_u][None, :] + self.h * r3_unit
                    d_val = fast_inside_indicator(
                        self.surface,
                        cand,
                        sample_spacing=self.sample_spacing,
                        sample_normals=self._sample_normals,
                    )
                    pts_u = cand[d_val >= 0.0]
                    self._cut_sample_starts[k_u] = cur
                    cur += len(pts_u)
                    self._cut_sample_ends[k_u] = cur
                    if len(pts_u) > 0:
                        new_chunks.append(pts_u)
                if new_chunks:
                    if len(self._cut_sample_coords) > 0:
                        self._cut_sample_coords = np.concatenate(
                            [self._cut_sample_coords, *new_chunks], axis=0
                        )
                    else:
                        self._cut_sample_coords = np.concatenate(new_chunks, axis=0)
                self.n_source_samples = self.n_inner * _NODES_PER_BOX + len(
                    self._cut_sample_coords
                )
        min_pts = (
            _OVERSAMPLED_MIN_PIECE_POINTS
            if (self.oversample_cut_cells and self.allow_nodal_correction)
            else None
        )
        for k in missing:
            piece_k = self.pieces[k]
            if (
                min_pts is not None
                and piece_k.volume > 0.0
                and len(piece_k.points) < min_pts
            ):
                piece_k = compute_cut_piece(
                    self.surface,
                    self._active_lo[self.n_inner + k],
                    self.h,
                    n_gauss=6,
                    sample_spacing=self.sample_spacing,
                    min_points=min_pts,
                    sample_normals=self._sample_normals,
                )
                self.pieces[k] = piece_k
            self.fits[k] = self._fit_one_cut_from_piece(k, piece_k)
