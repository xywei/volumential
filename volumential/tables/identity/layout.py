# SPDX-License-Identifier: MIT
"""Identity-built tables in Volumential's near-field table layout.

The public entry points of :mod:`volumential.tables.identity`:

* :func:`identity_cardinal_rows` gives the rows of any targets, with no table
  involved: every source mode's integral at each target, in the order of
  :class:`~volumential.tables.table.NearFieldInteractionTable`'s modes;
* :func:`build_identity_table` builds a whole near-field table, computing
  only the (case, target) rows its stored symmetry representatives need and
  storing only those representatives;
* :func:`register_identity_table` builds one and registers it in a
  :class:`~volumential.tables.cache.NearFieldInteractionTableManager` through
  the external-assembly route, so that a later solve loads it from the cache.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.tables.identity.channels import InverseDistanceChannel
from volumential.tables.identity.region import AxisAlignedBox
from volumential.tables.identity.routes import (
    ROUTE_NAMES,
    IdentityBuildConfig,
    IdentityRouteError,
    evaluate_rows,
    make_route_setup,
    plan_routes,
)


if TYPE_CHECKING:
    from volumential.tables.cache import (
        NearFieldInteractionTableManager,
        TableRequest,
    )
    from volumential.tables.table import NearFieldInteractionTable


__all__ = [
    "IDENTITY_GENERATOR_REVISION",
    "SUPPORTED_IDENTITY_KERNELS",
    "IdentityBuildCertificate",
    "build_identity_table",
    "identity_cardinal_rows",
    "register_identity_table",
]

#: Revision of the generator; recorded in every certificate and provenance.
IDENTITY_GENERATOR_REVISION = 1

#: The ``(dim, kernel_type)`` pairs this release builds.
SUPPORTED_IDENTITY_KERNELS = ((3, "Laplace"),)


@dataclass(frozen=True)
class IdentityBuildCertificate:
    """What an identity build did, recorded beside the table it produced.

    :attr q_order: the order.
    :attr source_box_extent: the source box width the table is for.
    :attr source_box_level: the level that width corresponds to.
    :attr n_representatives: stored entries (the symmetry representatives).
    :attr n_rows: (case, target) rows computed.
    :attr n_entries_computed: entries computed (``n_rows * q^3``).
    :attr rows_by_route: number of rows per route name.
    :attr route_threshold: the identity route's threshold in force.
    :attr route_threshold_uncapped: the threshold before the small-order cap.
    :attr table_scale: the unit-box table scale the error target refers to.
    :attr change_of_basis_amplification: per-axis max-norm amplification of
        the change from Legendre coefficients to cardinal values.
    :attr max_row_nodes: most Gauss nodes used in one axis of a row.
    :attr max_face_nodes: most Gauss nodes used by a semi-analytic face.
    :attr faces_recurrence: face problems solved by the in-face recurrence.
    :attr faces_semianalytic: face problems solved semi-analytically.
    :attr faces_skipped: faces skipped because their plane holds the target.
    :attr generator_revision: :data:`IDENTITY_GENERATOR_REVISION`.
    :attr seconds: wall time by stage (``setup``, ``representatives``, the
        enumeration of the stored entries, which the table object caches per
        process; ``plan``, ``rows``, ``scatter``, ``total``).
    """

    q_order: int
    source_box_extent: float
    source_box_level: int
    n_representatives: int
    n_rows: int
    n_entries_computed: int
    rows_by_route: Mapping[str, int]
    route_threshold: float
    route_threshold_uncapped: float
    table_scale: float
    change_of_basis_amplification: float
    max_row_nodes: int
    max_face_nodes: int
    faces_recurrence: int
    faces_semianalytic: int
    faces_skipped: int
    generator_revision: int = IDENTITY_GENERATOR_REVISION
    seconds: Mapping[str, float] = field(default_factory=dict)

    def as_provenance(self) -> dict[str, Any]:
        """Scalar summary for ``register_external_table(provenance=...)``.

        Wall times are left out, so that the provenance of a table is the
        same for every build of it.
        """
        out: dict[str, Any] = {
            "method": "identity",
            "generator_revision": int(self.generator_revision),
            "q_order": int(self.q_order),
            "n_representatives": int(self.n_representatives),
            "n_rows": int(self.n_rows),
            "route_threshold": float(self.route_threshold),
            "route_threshold_uncapped": float(self.route_threshold_uncapped),
            "table_scale": float(self.table_scale),
            "change_of_basis_amplification": float(
                self.change_of_basis_amplification),
            "max_row_nodes": int(self.max_row_nodes),
            "max_face_nodes": int(self.max_face_nodes),
        }
        for name in ROUTE_NAMES:
            out[f"rows_route_{name}"] = int(self.rows_by_route.get(name, 0))
        return out


# {{{ validation


def _require_supported(dim: Any, kernel_type: Any) -> None:
    if (dim, kernel_type) not in SUPPORTED_IDENTITY_KERNELS:
        supported = ", ".join(f"({d}, {k!r})" for d, k in SUPPORTED_IDENTITY_KERNELS)
        raise NotImplementedError(
            f"the identity builder does not support dim={dim!r}, "
            f"kernel_type={kernel_type!r}; supported: {supported}"
        )


def _require_q_order(q_order: Any, config: IdentityBuildConfig) -> int:
    try:
        q = int(q_order)
    except (TypeError, ValueError):
        q = 0
    if isinstance(q_order, bool) or q != q_order or q < 1:
        raise ValueError(f"q_order must be a positive integer, got {q_order!r}")
    if q > config.max_q_order:
        raise ValueError(
            f"q_order {q} exceeds max_q_order {config.max_q_order} of the "
            "identity builder configuration"
        )
    return q


def _require_level(level: Any) -> int:
    try:
        val = int(level)
    except (TypeError, ValueError):
        val = -1
    if isinstance(level, bool) or val != level or val < 0:
        raise ValueError(
            f"source_box_level must be a non-negative integer, got {level!r}")
    return val


def _require_extent(name: str, value: Any) -> float:
    val = float(value)
    if not (np.isfinite(val) and val > 0):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return val


# }}}


def identity_cardinal_rows(
    targets: np.ndarray,
    q_order: int,
    *,
    source_box_extent: float = 1.0,
    config: IdentityBuildConfig | None = None,
) -> np.ndarray:
    """Integrals of every cardinal source mode against ``1/(4 pi r)``.

    The source box is ``[0, b]^3`` with ``b`` = *source_box_extent*, its
    modes the tensor Lagrange cardinal functions at the Gauss-Legendre nodes
    ``b (x_i + 1) / 2``, as in
    :class:`~volumential.tables.table.NearFieldInteractionTable`.

    :arg targets: target points of shape ``(T, 3)`` in the same frame,
        anywhere: inside the box, outside it, or on its faces, edges and
        corners.
    :returns: an array of shape ``(T, q^3)``: entry ``[t, a0 q^2 + a1 q + a2]``
        is ``int l_a0(y0) l_a1(y1) l_a2(y2) / (4 pi |x_t - y|) dy``.
    :raises IdentityRouteError: if some target has no admissible route.
    """
    config = IdentityBuildConfig() if config is None else config
    q = _require_q_order(q_order, config)
    region = AxisAlignedBox(_require_extent("source_box_extent", source_box_extent))
    channel = InverseDistanceChannel()
    pts = np.asarray(targets, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"targets must have shape (T, 3), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("targets must be finite")
    phys = _physical_nodes(q, region.extent)
    nodes = region.to_reference(np.column_stack([phys, phys, phys]))[:, 0]
    setup = make_route_setup(q, channel, region, config, nodes=nodes)
    xi = region.to_reference(pts)
    plan = plan_routes(xi, setup, region)
    out = np.empty((pts.shape[0], q**3))

    def store(idx: np.ndarray, values: np.ndarray) -> None:
        out[idx] = values

    evaluate_rows(xi, setup, plan, channel, region, store)
    _scale_by_length(out, region.length_scale, channel.dim + channel.degree)
    if not np.all(np.isfinite(out)):
        bad = int(np.flatnonzero(~np.all(np.isfinite(out), axis=1))[0])
        raise IdentityRouteError(
            f"non-finite row at target {pts[bad].tolist()}; no route "
            "evaluated this target to a finite value"
        )
    return out


def _scale_by_length(values: np.ndarray, length: float, power: int) -> None:
    """Multiply *values* in place by ``length**power``, one factor at a time.

    The power itself can overflow where the scaled values are representable.
    """
    for _ in range(abs(int(power))):
        if power > 0:
            values *= length
        else:
            values /= length


def _physical_nodes(q: int, extent: float) -> np.ndarray:
    """The table's 1D points: ``0.5 b (x + 1)`` for the Gauss nodes ``x``."""
    nodes_1d, _ = np.polynomial.legendre.leggauss(q)
    return 0.5 * extent * (nodes_1d + 1.0)


def build_identity_table(
    dim: int,
    kernel_type: str,
    q_order: int,
    *,
    source_box_level: int = 0,
    root_extent: float = 1.0,
    config: IdentityBuildConfig | None = None,
) -> tuple[NearFieldInteractionTable, IdentityBuildCertificate]:
    """Build a near-field table by the identity.

    Only the symmetry representatives the table stores are filled (the same
    entries a Duffy build computes and the table cache stores), from the
    (case, target) rows they need.  The table's ``build_method`` is
    ``"ExternalAssembly"``.

    :arg dim: spatial dimension; 3 in this release.
    :arg kernel_type: ``"Laplace"`` in this release.
    :arg q_order: nodes per axis, from 1 to ``config.max_q_order``.
    :arg source_box_level: the table is for boxes of width
        ``root_extent * 2**(-source_box_level)``.
    :arg root_extent: the root box width.
    :returns: the built table and its :class:`IdentityBuildCertificate`.
    :raises NotImplementedError: for any other ``(dim, kernel_type)``.
    :raises IdentityRouteError: if some row has no admissible route; nothing
        is returned in that case.
    """
    from sumpy.kernel import LaplaceKernel

    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    t_start = time.perf_counter()
    _require_supported(dim, kernel_type)
    config = IdentityBuildConfig() if config is None else config
    q = _require_q_order(q_order, config)
    level = _require_level(source_box_level)
    extent = _require_extent("root_extent", root_extent) * 0.5**level
    region = AxisAlignedBox(extent)
    channel = InverseDistanceChannel()

    table_kwargs: dict[str, Any] = {
        "quad_order": q,
        "dim": 3,
        "kernel_type": "inv_power",
        "sumpy_kernel": LaplaceKernel(3),
        "source_box_extent": extent,
        "dtype": np.float64,
        "progress_bar": False,
    }
    table = NearFieldInteractionTable(**table_kwargs)
    first_points = np.asarray(table.q_points[:q], dtype=np.float64)
    nodes = region.to_reference(first_points)[:, 2]
    setup = make_route_setup(q, channel, region, config, nodes=nodes)
    t_setup = time.perf_counter()

    ids = np.asarray(table._get_invariant_entry_info()["entry_ids"], dtype=np.int64)
    t_ids = time.perf_counter()
    nq = np.int64(q**3)
    case = ids // (nq * nq)
    mode = ((ids // nq) % nq).astype(np.int64)
    row_key = case * nq + ids % nq
    row_keys, row_of_entry = np.unique(row_key, return_inverse=True)
    del case, row_key
    row_of_entry = row_of_entry.astype(np.int64).ravel()
    order = np.argsort(row_of_entry, kind="stable")
    starts = np.concatenate([[0], np.cumsum(np.bincount(row_of_entry,
                                                        minlength=row_keys.size))])
    all_targets = table._get_case_target_points()  # (3, n_cases, q^3)
    row_case = row_keys // nq
    row_target = row_keys % nq
    xi = region.to_reference(all_targets[:, row_case, row_target].T)
    plan = plan_routes(xi, setup, region)
    t_plan = time.perf_counter()

    values = np.empty(ids.size)
    scatter_seconds = 0.0

    def scatter(idx: np.ndarray, rows: np.ndarray) -> None:
        nonlocal scatter_seconds
        t0 = time.perf_counter()
        local = np.full(row_keys.size, -1, dtype=np.int64)
        local[idx] = np.arange(idx.size)
        pos = np.concatenate([order[starts[g]:starts[g + 1]] for g in idx])
        values[pos] = rows[local[row_of_entry[pos]], mode[pos]]
        scatter_seconds += time.perf_counter() - t0

    stats = evaluate_rows(xi, setup, plan, channel, region, scatter)
    _scale_by_length(values, region.length_scale, channel.dim + channel.degree)
    t_rows = time.perf_counter()

    if not np.all(np.isfinite(values)):
        bad = int(np.flatnonzero(~np.isfinite(values))[0])
        raise IdentityRouteError(
            f"non-finite entry {int(ids[bad])} in the identity build at q = {q}")

    table.set_reduced_table_data(ids, values)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    table.build_routing = None
    table.build_fallback_reason = None
    table.builder_revision = None
    # attributes a manager-built table carries as well
    setattr(table, "source_box_level", level)  # noqa: B010
    setattr(table, "kernel_type_cached", "inv_power")  # noqa: B010
    table.is_built = True
    t_end = time.perf_counter()

    certificate = IdentityBuildCertificate(
        q_order=q,
        source_box_extent=extent,
        source_box_level=level,
        n_representatives=int(ids.size),
        n_rows=int(row_keys.size),
        n_entries_computed=int(row_keys.size) * q**3,
        rows_by_route={name: int(stats[f"rows_{name}"]) for name in ROUTE_NAMES},
        route_threshold=setup.threshold,
        route_threshold_uncapped=setup.threshold_uncapped,
        table_scale=setup.table_scale,
        change_of_basis_amplification=setup.amplification,
        max_row_nodes=int(stats["max_row_nodes"]),
        max_face_nodes=int(stats["max_face_nodes"]),
        faces_recurrence=int(stats["faces_recurrence"]),
        faces_semianalytic=int(stats["faces_semianalytic"]),
        faces_skipped=int(stats["faces_skipped"]),
        seconds={
            "setup": t_setup - t_start,
            "representatives": t_ids - t_setup,
            "plan": t_plan - t_ids,
            "rows": t_rows - t_plan - scatter_seconds,
            "scatter": scatter_seconds,
            "total": t_end - t_start,
        },
    )
    for key, val in certificate.as_provenance().items():
        setattr(table, f"provenance_{key}", val)
    return table, certificate


def register_identity_table(
    manager: NearFieldInteractionTableManager,
    dim: int,
    kernel_type: str,
    q_order: int,
    *,
    source_box_level: int = 0,
    config: IdentityBuildConfig | None = None,
) -> tuple[TableRequest, IdentityBuildCertificate]:
    """Build a table by the identity and register it in *manager*'s cache.

    The table is built for the manager's ``root_extent`` at
    *source_box_level*, so that ``manager.get_table(dim, kernel_type,
    q_order, source_box_level)`` loads it afterwards instead of building one
    by Duffy quadrature.  The certificate's scalar summary is stored as the
    record's provenance (``provenance_method == "identity"`` and so on).

    A later request for the same slot that passes a ``build_config`` is not
    served from this record, which stores none: a writable manager rebuilds
    that slot by Duffy quadrature and replaces the record once that build and
    the cache write succeed, as for any cached table; a read-only manager
    raises :exc:`RuntimeError`.

    :returns: the cache request of the registered slot and the certificate.
    :raises RuntimeError: if *manager* is read-only, before anything is built.
    """
    _require_supported(dim, kernel_type)
    if manager._read_only:
        raise RuntimeError(
            "register_identity_table is not supported in read-only mode")
    table, certificate = build_identity_table(
        dim, kernel_type, q_order,
        source_box_level=source_box_level,
        root_extent=float(manager.root_extent),
        config=config,
    )
    request = manager.register_external_table(
        dim, kernel_type, q_order, table,
        source_box_level=source_box_level,
        provenance=certificate.as_provenance(),
    )
    return request, certificate
