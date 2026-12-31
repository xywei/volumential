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
)
from volumential.tables.table import _helpers as _h
from volumential.tables.table._nearfield_table import NearFieldInteractionTable


def _wrap_axis_derivative_kernel(
    base_kernel, component: tuple[int, ...], derivative_mode: str
):
    """Wrap *base_kernel* in ``AxisTargetDerivative`` or ``AxisSourceDerivative``."""
    from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative

    wrappers = {"target": AxisTargetDerivative, "source": AxisSourceDerivative}
    if derivative_mode not in wrappers:
        raise ValueError(
            f"derivative_mode must be 'target' or 'source', got {derivative_mode!r}"
        )
    knl = base_kernel
    for axis in reversed(component):
        knl = wrappers[derivative_mode](int(axis), knl)
    return knl


def _table_stored_bytes(tbl: NearFieldInteractionTable) -> int:
    """Return payload byte count stored by *tbl*."""
    if bool(getattr(tbl, "table_data_is_symmetry_reduced", False)):
        rids, rvals = tbl.get_reduced_table_data()
        return int(np.asarray(rvals).nbytes + np.asarray(rids).nbytes)
    return int(np.asarray(tbl.data).nbytes)


def _covariant_build_timings(
    spec: CovariantDerivativeOrbitSpec, t0: float, per_s: dict, per_reps: dict
) -> dict[str, object]:
    """Assemble standard build-timing summary dict for a covariant table set."""
    return {
        "total_s": time.perf_counter() - t0,
        "per_canonical_component_s": per_s,
        "per_canonical_component_reps": per_reps,
        "n_canonical_components": len(spec.canonical_components),
        "n_total_components": len(spec.components),
        "n_full_components": len(spec.full_components),
        "compression_factor": spec.compression_factor(),
        "full_matrix_compression_factor": spec.compression_factor(full_matrix=True),
    }


@dataclass(frozen=True)
class CovariantDerivativeTableSet:
    r"""Minimal :math:`B_d`-canonical table set for a derivative or tensor family."""

    spec: CovariantDerivativeOrbitSpec
    canonical_tables: dict[tuple[int, ...], NearFieldInteractionTable]
    component_kernels: dict[tuple[int, ...], object]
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
        self, component: Sequence[int], case_id: int, *, out_dtype=None
    ) -> np.ndarray:
        """Reconstruct the ``(n_q, n_q)`` matrix for *(component, case_id)*."""
        return reconstruct_derivative_case(
            self.canonical_tables, component, case_id,
            spec=self.spec, out_dtype=out_dtype,
        )

    def reconstruct_component_table(
        self, component: Sequence[int], *, sumpy_kernel=None,
        symmetry_reduced: bool = True,
    ) -> NearFieldInteractionTable:
        """Materialize a :class:`NearFieldInteractionTable` for *component*."""
        comp = tuple(int(a) for a in component)
        src = self.canonical_tables[self.spec.component_to_canonical(comp)[0]]
        dim, q, dt = int(src.dim), int(src.quad_order), np.dtype(src.dtype)
        n_q, n_p = int(src.n_q_points), int(src.n_pairs)
        if sumpy_kernel is None:
            sumpy_kernel = self.component_kernels.get(comp) or (
                self.component_kernels.get(tuple(sorted(comp)))
                if self.spec.symmetric else None
            )
        out = NearFieldInteractionTable(
            quad_order=q, dim=dim, dtype=dt.type, sumpy_kernel=sumpy_kernel,
            kernel_type=src.kernel_type, derive_kernel_func=False,
            source_box_extent=float(src.source_box_extent),
            precomputed_q_points=src.q_points, progress_bar=False,
            _precomputed_gallery=(
                list(src.interaction_case_vecs), src.case_encode,
                src.case_indices.copy(),
            ),
        )
        out.mode_normalizers[:] = src.mode_normalizers
        out.kernel_exterior_normalizers[:] = src.kernel_exterior_normalizers
        if hasattr(src, "source_box_level"):
            out.source_box_level = src.source_box_level
        _, c_cids, b_codes, cov_s = self.spec.case_map_for_component(
            comp, src.interaction_case_vecs, src.case_encode, src.case_indices
        )
        t_ids = (
            np.asarray(out._get_invariant_entry_ids(), np.int64)
            if symmetry_reduced and sumpy_kernel is not None
            else np.arange(int(src.n_cases) * n_p, dtype=np.int64)
        )
        np64, nq64 = np.int64(n_p), np.int64(n_q)
        cids, rem = t_ids // np64, t_ids % np64
        bc = b_codes[cids]
        s_c = np.asarray(b_code_apply_node_index(bc, rem // nq64, q, dim), np.int64)
        t_c = np.asarray(b_code_apply_node_index(bc, rem % nq64, q, dim), np.int64)
        s_ids = c_cids[cids].astype(np.int64) * np64 + s_c * nq64 + t_c
        vals = (
            cov_s[cids].astype(dt) * np.asarray(src._eval_full_ids(s_ids), dt)
        ).astype(dt, copy=False)
        if symmetry_reduced and sumpy_kernel is not None:
            out.set_reduced_table_data(t_ids, vals)
        else:
            out.data = vals
        out.build_method, out.is_built = _h.EXTERNAL_TABLE_BUILD_METHOD, True
        return out

    def stored_bytes(self) -> int:
        """Total bytes stored across the canonical component tables in this set."""
        return sum(_table_stored_bytes(t) for t in self.canonical_tables.values())

    def estimated_unreduced_component_bytes(
        self, *, full_matrix: bool = False
    ) -> int:
        """Estimated bytes if every component were stored separately."""
        comps = self.spec.full_components if full_matrix else self.spec.components
        return sum(
            _table_stored_bytes(
                self.canonical_tables[self.spec.component_to_canonical(c)[0]]
            )
            for c in comps
        )


def build_covariant_derivative_table_set(
    base_kernel, quad_order: int, *, dim: int | None = None, order: int = 1,
    symmetric: bool = True, derivative_mode: str = "target",
    component_kernel_factory=None, source_box_extent: float = 1.0,
    dtype=np.float64, cl_ctx=None, queue=None,
    build_config: _h.DuffyBuildConfig | None = None,
    kernel_extra_kwargs: Mapping | None = None, progress_bar: bool = False,
    **build_kwargs,
) -> CovariantDerivativeTableSet:
    r"""Build ONLY minimal :math:`B_d`-canonical component tables."""
    eff_dim = int(getattr(base_kernel, "dim", 0) if dim is None else dim)
    spec = CovariantDerivativeOrbitSpec(eff_dim, int(order), bool(symmetric))
    if component_kernel_factory is None and base_kernel is None:
        raise ValueError("base_kernel or component_kernel_factory is required")
    mk = component_kernel_factory or (
        lambda c: _wrap_axis_derivative_kernel(base_kernel, c, derivative_mode)
    )
    t_tot0 = time.perf_counter()
    c_tbls: dict[tuple[int, ...], NearFieldInteractionTable] = {}
    c_knls: dict[tuple[int, ...], object] = {}
    per_s: dict[tuple[int, ...], float] = {}
    per_reps: dict[tuple[int, ...], int] = {}
    for comp in spec.canonical_components:
        c_knls[comp] = (knl := mk(comp))
        tbl = NearFieldInteractionTable(
            quad_order=int(quad_order), dim=eff_dim, sumpy_kernel=knl,
            derive_kernel_func=False, source_box_extent=float(source_box_extent),
            dtype=dtype, progress_bar=progress_bar,
        )
        t0 = time.perf_counter()
        tbl.build_table(
            cl_ctx=cl_ctx, queue=queue, build_config=build_config,
            kernel_extra_kwargs=kernel_extra_kwargs, **build_kwargs,
        )
        per_s[comp] = time.perf_counter() - t0
        per_reps[comp] = len(tbl.get_reduced_entry_ids())
        c_tbls[comp] = tbl
    for comp in spec.full_components:
        c_knls.setdefault(comp, mk(comp))
    return CovariantDerivativeTableSet(
        spec=spec, canonical_tables=c_tbls, component_kernels=c_knls,
        build_timings=_covariant_build_timings(spec, t_tot0, per_s, per_reps),
    )
