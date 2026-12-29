# SPDX-License-Identifier: MIT
"""Covariant derivative and tensor canonical near-field table sets."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from volumential.tables.orbits import (
    CovariantDerivativeOrbitSpec,
    b_code_apply_node_index,
    reconstruct_derivative_case,
    unfold_reduced_entries,
)
from volumential.tables.table._helpers import (
    EXTERNAL_TABLE_BUILD_METHOD,
    DuffyBuildConfig,
)
from volumential.tables.table._nearfield_table import NearFieldInteractionTable


def _wrap_axis_derivative_kernel(
    base_kernel, component: tuple[int, ...], derivative_mode: str
):
    """Wrap *base_kernel* in ``AxisTargetDerivative`` or ``AxisSourceDerivative``."""
    from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative

    if derivative_mode == "target":
        wrapper = AxisTargetDerivative
    elif derivative_mode == "source":
        wrapper = AxisSourceDerivative
    else:
        raise ValueError(
            f"derivative_mode must be 'target' or 'source', got {derivative_mode!r}"
        )
    knl = base_kernel
    for axis in reversed(component):
        knl = wrapper(int(axis), knl)
    return knl


@dataclass(frozen=True)
class CovariantDerivativeTableSet:
    r"""Minimal :math:`B_d`-canonical table set for a derivative or tensor family.

    Stores only the :math:`S_d`-inequivalent canonical component tables
    (e.g., ``1`` table :math:`\partial_x G` for a 2D/3D gradient instead of
    :math:`d`, or ``2`` tables :math:`(\partial_{xx} G, \partial_{xy} G)` for
    a 2D/3D symmetric Hessian, Stokeslet, Navier--Cauchy elasticity, or Maxwell
    dyadic instead of ``6--9``) and reconstructs any component or case on
    demand via the closed-form 6-bit :math:`B_d` covariant action.
    """

    #: Covariant orbit specification for this derivative or tensor family.
    spec: CovariantDerivativeOrbitSpec
    #: Built canonical component tables keyed by canonical component tuple.
    canonical_tables: dict[tuple[int, ...], NearFieldInteractionTable]
    #: Component kernels used to build the canonical tables.
    component_kernels: dict[tuple[int, ...], object]
    #: Per-component and aggregate build timings and entry counts.
    build_timings: dict[str, object]

    @property
    def dim(self) -> int:
        """Spatial dimension (2 or 3)."""
        return int(self.spec.dim)

    @property
    def quad_order(self) -> int:
        """1D quadrature order per axis."""
        return int(next(iter(self.canonical_tables.values())).quad_order)

    @property
    def source_box_extent(self) -> float:
        """Source box side length of the canonical tables."""
        return float(next(iter(self.canonical_tables.values())).source_box_extent)

    def reconstruct_case(
        self,
        component: Sequence[int],
        case_id: int,
        *,
        out_dtype=None,
    ) -> np.ndarray:
        """Reconstruct the ``(n_q, n_q)`` matrix for *(component, case_id)*."""
        return reconstruct_derivative_case(
            self.canonical_tables,
            component,
            case_id,
            spec=self.spec,
            out_dtype=out_dtype,
        )

    def reconstruct_component_table(
        self,
        component: Sequence[int],
        *,
        sumpy_kernel=None,
        symmetry_reduced: bool = True,
    ) -> NearFieldInteractionTable:
        """Materialize a :class:`NearFieldInteractionTable` for *component*.

        Performs symmetry reconstruction without any quadrature.

        When ``symmetry_reduced=True`` (the default), evaluates only the
        requested component's orbit representatives directly from the canonical
        component table via covariant :math:`B_d` indexing—never forming a
        dense full-table array.
        """
        comp = tuple(int(a) for a in component)
        canon_comp, _ = self.spec.component_to_canonical(comp)
        src_tbl = self.canonical_tables[canon_comp]
        dim = int(src_tbl.dim)
        q = int(src_tbl.quad_order)
        n_q = int(src_tbl.n_q_points)
        n_pairs = int(src_tbl.n_pairs)
        dtype = np.dtype(src_tbl.dtype)

        if sumpy_kernel is None:
            sumpy_kernel = self.component_kernels.get(comp)
            if sumpy_kernel is None and self.spec.symmetric:
                sumpy_kernel = self.component_kernels.get(tuple(sorted(comp)))

        out_tbl = NearFieldInteractionTable(
            quad_order=q,
            dim=dim,
            dtype=dtype.type,
            sumpy_kernel=sumpy_kernel,
            kernel_type=src_tbl.kernel_type,
            derive_kernel_func=False,
            source_box_extent=float(src_tbl.source_box_extent),
            precomputed_q_points=src_tbl.q_points,
            _precomputed_gallery=(
                list(src_tbl.interaction_case_vecs),
                src_tbl.case_encode,
                src_tbl.case_indices.copy(),
            ),
            progress_bar=False,
        )
        out_tbl.mode_normalizers[:] = src_tbl.mode_normalizers
        out_tbl.kernel_exterior_normalizers[:] = src_tbl.kernel_exterior_normalizers
        if hasattr(src_tbl, "source_box_level"):
            out_tbl.source_box_level = src_tbl.source_box_level

        _, canon_cids, case_b_codes, case_cov_signs = (
            self.spec.case_map_for_component(
                comp,
                src_tbl.interaction_case_vecs,
                src_tbl.case_encode,
                src_tbl.case_indices,
            )
        )

        if symmetry_reduced and sumpy_kernel is not None:
            target_ids = np.asarray(
                out_tbl._get_invariant_entry_ids(), dtype=np.int64
            )
        else:
            target_ids = np.arange(int(src_tbl.n_cases) * n_pairs, dtype=np.int64)

        cids = target_ids // np.int64(n_pairs)
        rem = target_ids - cids * np.int64(n_pairs)
        s_idx = rem // np.int64(n_q)
        t_idx = rem - s_idx * np.int64(n_q)
        bc = case_b_codes[cids]
        cov_s = case_cov_signs[cids]
        s_canon = np.asarray(
            b_code_apply_node_index(bc, s_idx, q, dim), dtype=np.int64
        )
        t_canon = np.asarray(
            b_code_apply_node_index(bc, t_idx, q, dim), dtype=np.int64
        )
        src_full_ids = (
            canon_cids[cids].astype(np.int64) * np.int64(n_pairs)
            + s_canon * np.int64(n_q)
            + t_canon
        )

        if bool(getattr(src_tbl, "table_data_is_symmetry_reduced", False)):
            structure = src_tbl._get_orbit_structure()
            if structure is not None:
                rids, rvals = src_tbl.get_reduced_table_data()
                base_vals = unfold_reduced_entries(
                    structure, rids, rvals, src_full_ids
                )
            else:
                info = src_tbl._get_orbit_canonical_info()
                mapped_ids = np.asarray(
                    info["canonical_entry_ids"][src_full_ids], dtype=np.int64
                )
                mapped_scales = np.asarray(
                    info["canonical_scales"][src_full_ids], dtype=dtype
                )
                base_vals = mapped_scales * np.asarray(
                    src_tbl.get_entry_data_for_full_indices(mapped_ids), dtype=dtype
                )
        else:
            base_vals = np.asarray(src_tbl.data[src_full_ids], dtype=dtype)

        vals = (cov_s.astype(dtype) * np.asarray(base_vals, dtype=dtype)).astype(
            dtype, copy=False
        )
        if symmetry_reduced and sumpy_kernel is not None:
            out_tbl.set_reduced_table_data(target_ids, vals)
        else:
            out_tbl.data = vals
        out_tbl.build_method = EXTERNAL_TABLE_BUILD_METHOD
        out_tbl.is_built = True
        return out_tbl

    def stored_bytes(self) -> int:
        """Total bytes stored across the canonical component tables in this set."""
        total = 0
        for tbl in self.canonical_tables.values():
            if bool(getattr(tbl, "table_data_is_symmetry_reduced", False)):
                rids, rvals = tbl.get_reduced_table_data()
                total += int(np.asarray(rvals).nbytes + np.asarray(rids).nbytes)
            else:
                total += int(np.asarray(tbl.data).nbytes)
        return total

    def estimated_unreduced_component_bytes(
        self, *, full_matrix: bool = False
    ) -> int:
        """Estimated bytes if every component were stored separately."""
        comps = self.spec.full_components if full_matrix else self.spec.components
        total = 0
        for comp in comps:
            canon_comp, _ = self.spec.component_to_canonical(comp)
            tbl = self.canonical_tables[canon_comp]
            if bool(getattr(tbl, "table_data_is_symmetry_reduced", False)):
                rids, rvals = tbl.get_reduced_table_data()
                total += int(np.asarray(rvals).nbytes + np.asarray(rids).nbytes)
            else:
                total += int(np.asarray(tbl.data).nbytes)
        return total


def build_covariant_derivative_table_set(
    base_kernel,
    quad_order: int,
    *,
    dim: int | None = None,
    order: int = 1,
    symmetric: bool = True,
    derivative_mode: str = "target",
    component_kernel_factory=None,
    source_box_extent: float = 1.0,
    dtype=np.float64,
    cl_ctx=None,
    queue=None,
    build_config: DuffyBuildConfig | None = None,
    kernel_extra_kwargs: Mapping | None = None,
    progress_bar: bool = False,
    **build_kwargs,
) -> CovariantDerivativeTableSet:
    r"""Build ONLY minimal :math:`B_d`-canonical component tables.

    Constructs canonical tables for a derivative or tensor family.

    For a 3D gradient (``order=1``), builds only **1** canonical table
    (:math:`\partial_x G`) instead of 3 (**3x** less build time and VRAM). For
    a 3D symmetric second derivative or rank-2 Cartesian tensor (``order=2``,
    ``symmetric=True``; e.g., Hessian, Stokeslet, Navier--Cauchy elasticity, or
    Maxwell dyadic), builds only **2** canonical tables (``(0, 0)`` and
    ``(0, 1)``) instead of 6--9 (**3x--4.5x** less build time and VRAM).

    :arg base_kernel: Isotropic scalar :mod:`sumpy` kernel (may be ``None``
        when *component_kernel_factory* and *dim* are supplied).
    :arg quad_order: 1D Gauss--Legendre order per axis.
    :arg dim: Spatial dimension (2 or 3); inferred from *base_kernel* if omitted.
    :arg order: Derivative order / tensor rank (default ``1``).
    :arg symmetric: Whether tensor components are symmetric (default ``True``).
    :arg derivative_mode: ``"target"`` or ``"source"`` axis derivatives when
        *component_kernel_factory* is ``None``.
    :arg component_kernel_factory: Optional callable ``(component_tuple) -> kernel``
        returning the :mod:`sumpy` kernel for a component (e.g.,
        ``lambda ij: stokes_velocity(3, *ij)``).
    :returns: A :class:`CovariantDerivativeTableSet` holding the built canonical
        tables and timing/compression statistics.
    """
    eff_dim = int(getattr(base_kernel, "dim", 0) if dim is None else dim)
    spec = CovariantDerivativeOrbitSpec(
        dim=eff_dim, order=int(order), symmetric=bool(symmetric)
    )
    if component_kernel_factory is None and base_kernel is None:
        raise ValueError(
            "either base_kernel or component_kernel_factory must be provided"
        )

    t_total0 = time.perf_counter()
    canonical_tables: dict[tuple[int, ...], NearFieldInteractionTable] = {}
    component_kernels: dict[tuple[int, ...], object] = {}
    per_comp_s: dict[tuple[int, ...], float] = {}
    per_comp_reps: dict[tuple[int, ...], int] = {}

    for comp in spec.canonical_components:
        knl = (
            component_kernel_factory(comp)
            if component_kernel_factory is not None
            else _wrap_axis_derivative_kernel(base_kernel, comp, derivative_mode)
        )
        component_kernels[comp] = knl
        tbl = NearFieldInteractionTable(
            quad_order=int(quad_order),
            dim=eff_dim,
            sumpy_kernel=knl,
            derive_kernel_func=False,
            source_box_extent=float(source_box_extent),
            dtype=dtype,
            progress_bar=progress_bar,
        )
        t0 = time.perf_counter()
        tbl.build_table(
            cl_ctx=cl_ctx,
            queue=queue,
            build_config=build_config,
            kernel_extra_kwargs=kernel_extra_kwargs,
            **build_kwargs,
        )
        per_comp_s[comp] = time.perf_counter() - t0
        per_comp_reps[comp] = len(tbl.get_reduced_entry_ids())
        canonical_tables[comp] = tbl

    # Populate component_kernels metadata for all components so
    # reconstruct_component_table can construct symmetry-reduced tables cleanly.
    for comp in spec.full_components:
        if comp not in component_kernels:
            component_kernels[comp] = (
                component_kernel_factory(comp)
                if component_kernel_factory is not None
                else _wrap_axis_derivative_kernel(base_kernel, comp, derivative_mode)
            )

    timings: dict[str, object] = {
        "total_s": time.perf_counter() - t_total0,
        "per_canonical_component_s": per_comp_s,
        "per_canonical_component_reps": per_comp_reps,
        "n_canonical_components": len(spec.canonical_components),
        "n_total_components": len(spec.components),
        "n_full_components": len(spec.full_components),
        "compression_factor": spec.compression_factor(),
        "full_matrix_compression_factor": spec.compression_factor(full_matrix=True),
    }
    return CovariantDerivativeTableSet(
        spec=spec,
        canonical_tables=canonical_tables,
        component_kernels=component_kernels,
        build_timings=timings,
    )
