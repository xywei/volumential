# SPDX-License-Identifier: MIT
"""Identity-built tables in Volumential's near-field table layout."""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.tables.identity import (
    polyharmonic as _poly,
    routes as _routes,
    second_derivatives as _d2,
    third_derivatives as _d3,
)
from volumential.tables.identity.channels import InverseDistanceChannel
from volumential.tables.identity.log_channel import LogDistanceChannel
from volumential.tables.identity.planar_routes import mode_integrals
from volumential.tables.identity.region import AxisAlignedBox
from volumential.tables.identity.routes import (
    ROUTE_NAMES,
    IdentityBuildConfig,
    IdentityRouteError,
    RoutePlan,
    RouteSetup,
)


if TYPE_CHECKING:
    from volumential.tables.cache import (
        NearFieldInteractionTableManager,
        TableRequest,
    )
    from volumential.tables.table import NearFieldInteractionTable


__all__ = [
    "AUTOMATIC_IDENTITY_KERNELS", "IDENTITY_GENERATOR_REVISION",
    "IDENTITY_ORDER_LIMITS", "INTERNAL_IDENTITY_KERNELS",
    "POWER_IDENTITY_KERNELS", "SUPPORTED_IDENTITY_KERNELS",
    "IdentityBuildCertificate", "build_identity_table", "identity_cardinal_rows",
    "max_identity_order", "register_identity_table",
]

#: Revision of the generator recorded in certificates and provenance.
IDENTITY_GENERATOR_REVISION = 1

#: ``(dim, kernel_type)`` pairs built for user-facing kernels.
SUPPORTED_IDENTITY_KERNELS = (
    (3, "Laplace"), (2, "Laplace"), (2, "Laplace-Dx"), (2, "Laplace-Dy"),
    (3, "Biharmonic"), (2, "Biharmonic"),
    (3, "Laplace-Dx"), (3, "Laplace-Dy"), (3, "Laplace-Dz"),
    (3, "Biharmonic-Dx"), (3, "Biharmonic-Dy"), (3, "Biharmonic-Dz"),
    (2, "Biharmonic-Dx"), (2, "Biharmonic-Dy"),
)

#: Pairs routed automatically by the table manager up to :func:`max_identity_order`.
AUTOMATIC_IDENTITY_KERNELS = SUPPORTED_IDENTITY_KERNELS

#: Second and third biharmonic derivatives built as bases for table recipes.
INTERNAL_IDENTITY_KERNELS = tuple(
    (dim, f"Biharmonic-D{''.join(ax)}")
    for order in (2, 3) for dim in (3, 2)
    for ax in itertools.combinations_with_replacement("xyz"[:dim], order)
)

#: Pure distance powers ``"Power<p>"`` and ``"PowerLog<p>"`` without scale.
POWER_IDENTITY_KERNELS = (
    *((3, f"Power{p}") for p in range(-1, _poly.HIGHEST_POWER + 1)),
    *((2, f"PowerLog{p}") for p in range(0, _poly.HIGHEST_POWER + 1, 2)),
    *((2, f"Power{p}") for p in range(0, _poly.HIGHEST_POWER + 1, 2)),
)

_ALL_KERNELS = (
    SUPPORTED_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS + POWER_IDENTITY_KERNELS)
_ORDER_LIMITS = {(3, f"Laplace-D{a}"): 14 for a in "xyz"}
#: Per-pair order limits below ``IdentityBuildConfig.max_q_order`` (read-only).
IDENTITY_ORDER_LIMITS: Mapping[tuple[int, str], int] = MappingProxyType(
    _ORDER_LIMITS)
_KERNEL_SCALE_TYPES = {(3, "Laplace"): "inv_power", (2, "Laplace"): "log"}


@dataclass(frozen=True)
class IdentityBuildCertificate:
    """Summary of routes, accuracy parameters, and timings of an identity build."""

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
    dim: int = 3
    kernel_type: str = "Laplace"
    rows_beyond_budget: int = 0

    def as_provenance(self) -> dict[str, Any]:
        """Scalar provenance dictionary for table-manager registration."""
        ints = ("generator_revision", "q_order", "n_representatives", "n_rows",
                "max_row_nodes", "max_face_nodes")
        floats = ("route_threshold", "route_threshold_uncapped", "table_scale",
                  "change_of_basis_amplification")
        return {
            "method": "identity",
            **{k: int(getattr(self, k)) for k in ints},
            **{k: float(getattr(self, k)) for k in floats},
            **{f"rows_route_{n}": int(self.rows_by_route.get(n, 0))
               for n in ROUTE_NAMES},
        }


def _require_supported(dim: Any, kernel_type: Any) -> None:
    if (dim, kernel_type) not in _ALL_KERNELS:
        sup = ", ".join(f"({d}, {k!r})" for d, k in SUPPORTED_IDENTITY_KERNELS)
        raise NotImplementedError(
            f"the identity builder does not support dim={dim!r}, "
            f"kernel_type={kernel_type!r}; supported: {sup}")


def _require_int(name: str, value: Any, minimum: int) -> int:
    try:
        iv = int(value)
    except (TypeError, ValueError):
        iv = minimum - 1
    if isinstance(value, bool) or iv != value or iv < minimum:
        kind = "positive" if minimum == 1 else "non-negative"
        raise ValueError(f"{name} must be a {kind} integer, got {value!r}")
    return iv


def max_identity_order(
    dim: int, kernel_type: str, config: IdentityBuildConfig | None = None
) -> int:
    """Highest order built by the identity builder for ``(dim, kernel_type)``."""
    _require_supported(dim, kernel_type)
    cap = int((IdentityBuildConfig() if config is None else config).max_q_order)
    limit = _ORDER_LIMITS.get((dim, kernel_type))
    return cap if limit is None else min(cap, limit)


def _validate_order(
    dim: int, kernel_type: str, q_order: int, config: IdentityBuildConfig | None
) -> tuple[int, IdentityBuildConfig]:
    _require_supported(dim, kernel_type)
    cfg = IdentityBuildConfig() if config is None else config
    q = _require_int("q_order", q_order, 1)
    limit = _ORDER_LIMITS.get((dim, kernel_type))
    if limit is not None and q > limit:
        raise NotImplementedError(
            f"the identity builder builds {kernel_type!r} in {dim}D up to order "
            f"{limit}, got q_order {q}: higher orders of this table are not "
            "validated; build it by Duffy quadrature (builder='duffy', or the "
            "table manager's automatic builder)")
    if q > cfg.max_q_order:
        raise ValueError(
            f"q_order {q} exceeds max_q_order {cfg.max_q_order} of the "
            "identity builder configuration")
    return q, cfg


def _channel_for(dim: int, kernel_type: str) -> Any:
    if kernel_type.startswith("Power"):
        suf = kernel_type.removeprefix("Power")
        p = int(suf.removeprefix("Log"))
        return (_poly.DistancePowerLogChannel(power=p, scale=1.0)
                if suf.startswith("Log") else (
                    _poly.DistancePowerChannel(power=p, scale=1.0) if p % 2
                    else _poly.EvenPowerChannel(power=p, dim=dim)))
    family, _, suf = kernel_type.partition("-D")
    axes = tuple("xyz".index(axis) for axis in suf)
    sc = _poly._BIHARMONIC_SCALE_3D if dim == 3 else _poly._BIHARMONIC_SCALE_2D
    if len(axes) == 3:
        return (_d3.DistanceThirdDerivativeChannel if dim == 3
                else _d3.PowerLogThirdDerivativeChannel)(axes, scale=sc)
    if len(axes) == 2:
        return (_d2.DistanceHessianChannel if dim == 3
                else _d2.PowerLogHessianChannel)(axes, scale=sc)
    axis = axes[0] if axes else None
    if family == "Biharmonic":
        return (_poly.DistancePowerChannel(power=1, scale=sc, target_derivative=axis)
                if dim == 3 else _poly.DistancePowerLogChannel(
                    power=2, scale=sc, target_derivative=axis))
    return (InverseDistanceChannel if dim == 3 else LogDistanceChannel)(
        target_derivative=axis)


def _sumpy_kernel_for(dim: int, kernel_type: str) -> Any:
    if kernel_type.startswith("Power"):
        from volumential.kernels.free_space import distance_power

        suf = kernel_type.removeprefix("Power")
        return distance_power(
            dim, int(suf.removeprefix("Log")), logarithm=suf.startswith("Log"))
    from sumpy.kernel import AxisTargetDerivative, BiharmonicKernel, LaplaceKernel

    family, _, suf = kernel_type.partition("-D")
    kernel = BiharmonicKernel(dim) if family == "Biharmonic" else LaplaceKernel(dim)
    for axis in reversed(suf):
        kernel = AxisTargetDerivative("xyz".index(axis), kernel)
    return kernel


def _route_setup(
    q: int, ch: Any, reg: AxisAlignedBox, cfg: IdentityBuildConfig, pts: np.ndarray,
) -> RouteSetup:
    return _routes._make_route_setup_nd(reg.dim, q, ch, reg, cfg, pts)


def _eval_rows(
    xi: np.ndarray, setup: RouteSetup, plan: RoutePlan, channel: Any,
    region: AxisAlignedBox, on_rows: Any,
) -> dict[str, Any]:
    own = getattr(channel, "evaluate_rows", None)
    return (own(xi, setup, plan, on_rows) if own is not None
            else _routes._evaluate_rows_nd(
                region.dim, xi, setup, plan, channel, region, on_rows,
                1024 if region.dim == 2 else 512))


class _PhysicalTerms:
    def __init__(
        self, channel: Any, region: AxisAlignedBox, setup: RouteSetup,
        xi: np.ndarray,
    ) -> None:
        self.w, self.power = region.length_scale, channel.dim + channel.degree
        self.mode_shift: np.ndarray | None = None
        self.row_term: np.ndarray | None = None
        self.factor = (channel.scale * math.log(self.w)
                       if getattr(channel, "has_log_term", False) else 0.0)
        if self.factor:
            if isinstance(channel, LogDistanceChannel):
                self.mode_shift = mode_integrals(setup.change_of_basis).ravel()
            elif getattr(channel, "log_term_is_constant", False):
                self.mode_shift = channel.log_term(
                    xi[:1], setup.change_of_basis).ravel()
            else:
                t = channel.log_term(xi, setup.change_of_basis)
                self.row_term = t.reshape(t.shape[0] * t.shape[1], t.shape[2])

    def apply(
        self, values: np.ndarray, modes: np.ndarray | None = None,
        rows: np.ndarray | None = None,
    ) -> None:
        if self.mode_shift is not None:
            values += self.factor * (
                self.mode_shift if modes is None else self.mode_shift[modes])
        elif self.row_term is not None:
            values += self.factor * (
                self.row_term.T if modes is None else self.row_term[modes, rows])
        with np.errstate(over="ignore"):
            for _ in range(abs(int(self.power))):
                if self.power > 0:
                    values *= self.w
                else:
                    values /= self.w


class _RowIndex:
    def __init__(self, ids: np.ndarray, n_q: int, n_cases: int) -> None:
        self.n_q = np.int64(n_q)
        bounds = np.searchsorted(
            ids, np.arange(n_cases + 1, dtype=np.int64) * (self.n_q * self.n_q))
        self.order = np.empty(ids.size, dtype=np.int32)
        cases, targets, counts = [], [], []
        for c in range(n_cases):
            lo, hi = int(bounds[c]), int(bounds[c + 1])
            if lo < hi:
                tgt = ids[lo:hi] % self.n_q
                self.order[lo:hi] = np.argsort(tgt, kind="stable")
                u, cnt = np.unique(tgt, return_counts=True)
                cases.append(np.full(u.size, c, dtype=np.int64))
                targets.append(u.astype(np.int64))
                counts.append(cnt.astype(np.int64))
        emp = np.empty(0, dtype=np.int64)
        self.row_case = np.concatenate(cases) if cases else emp
        self.row_target = np.concatenate(targets) if targets else emp
        cnt_all = np.concatenate(counts) if counts else emp
        self.starts = np.concatenate([np.zeros(1, dtype=np.int64),
                                      np.cumsum(cnt_all)])
        self.case_start = bounds[:-1].astype(np.int64)

    def positions(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo, cnt = self.starts[idx], self.starts[idx + 1] - self.starts[idx]
        local = np.repeat(np.arange(idx.size, dtype=np.int64), cnt)
        within = np.arange(int(cnt.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(cnt) - cnt, cnt)
        pos = self.case_start[self.row_case[idx]][local] + self.order[
            np.repeat(lo, cnt) + within]
        return pos, local


@dataclass(frozen=True)
class _Filled:
    setup: RouteSetup
    plan: RoutePlan
    stats: Mapping[str, Any]
    n_entries: int
    seconds: Mapping[str, float]


def _fill_table(
    table: Any, channel: Any, region: AxisAlignedBox, config: IdentityBuildConfig,
) -> _Filled:
    dim, q, t_start = region.dim, int(table.quad_order), time.perf_counter()
    if dim == 2:
        table.build_normalizer_table()
        table.has_normalizers = True
    nodes = region.to_reference(
        np.asarray(table.q_points[:q], dtype=np.float64))[:, dim - 1]
    setup = _route_setup(q, channel, region, config, nodes)
    t_setup, ids = time.perf_counter(), np.asarray(
        table._get_invariant_entry_ids(), dtype=np.int64)
    if ids.size > 1 and not np.all(ids[:-1] < ids[1:]):
        ids = np.sort(ids)
    t_ids, ridx = time.perf_counter(), _RowIndex(ids, q**dim, int(table.n_cases))
    xi = region.to_reference(
        table._get_case_target_points()[:, ridx.row_case, ridx.row_target].T)
    plan = _routes._plan_routes_nd(dim, xi, setup, None if dim == 2 else region)
    t_plan, values, physical, scatter_s = (
        time.perf_counter(), np.empty(ids.size),
        _PhysicalTerms(channel, region, setup, xi), 0.0)

    def scatter(idx: np.ndarray, rows: np.ndarray) -> None:
        nonlocal scatter_s
        t0 = time.perf_counter()
        pos, local = ridx.positions(idx)
        mode = (ids[pos] // ridx.n_q) % ridx.n_q
        chunk = rows[local, mode]
        physical.apply(chunk, mode, idx[local])
        values[pos], scatter_s = chunk, scatter_s + time.perf_counter() - t0

    stats = _eval_rows(xi, setup, plan, channel, region, scatter)
    t_rows = time.perf_counter()
    if not np.all(np.isfinite(values)):
        bad = int(np.flatnonzero(~np.isfinite(values))[0])
        raise IdentityRouteError(
            f"non-finite entry {int(ids[bad])} in the identity build at q = {q}")
    table.set_reduced_table_data(ids, values)
    return _Filled(
        setup, plan, stats, int(ids.size),
        {"setup": t_setup - t_start, "representatives": t_ids - t_setup,
         "plan": t_plan - t_ids, "rows": t_rows - t_plan - scatter_s,
         "scatter": scatter_s})


def _pos_float(name: str, value: Any) -> float:
    val = float(value)
    if not (np.isfinite(val) and val > 0):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return val


def identity_cardinal_rows(
    targets: np.ndarray, q_order: int, *, kernel_type: str = "Laplace",
    source_box_extent: float = 1.0, config: IdentityBuildConfig | None = None,
) -> np.ndarray:
    """Evaluate cardinal source-mode integrals ``(T, q^d)`` at *targets*."""
    pts = np.asarray(targets, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(
            f"targets must have shape (T, 2) or (T, 3), got {pts.shape}")
    dim, ext = int(pts.shape[1]), _pos_float("source_box_extent", source_box_extent)
    q, cfg = _validate_order(dim, kernel_type, q_order, config)
    if not np.all(np.isfinite(pts)):
        raise ValueError("targets must be finite")
    region, channel = AxisAlignedBox(ext, dim=dim), _channel_for(dim, kernel_type)
    phys = 0.5 * ext * (np.polynomial.legendre.leggauss(q)[0] + 1.0)
    setup = _route_setup(q, channel, region, cfg, region.to_reference(
        np.column_stack([phys] * dim))[:, 0])
    xi, out = region.to_reference(pts), np.empty((pts.shape[0], q**dim))
    plan = _routes._plan_routes_nd(dim, xi, setup, None if dim == 2 else region)
    _eval_rows(xi, setup, plan, channel, region, out.__setitem__)
    _PhysicalTerms(channel, region, setup, xi).apply(out)
    if not np.all(np.isfinite(out)):
        bad = int(np.flatnonzero(~np.all(np.isfinite(out), axis=1))[0])
        raise IdentityRouteError(
            f"non-finite row at target {pts[bad].tolist()}; no route "
            "evaluated this target to a finite value")
    return out


def build_identity_table(
    dim: int, kernel_type: str, q_order: int, *, source_box_level: int = 0,
    root_extent: float = 1.0, config: IdentityBuildConfig | None = None,
) -> tuple[NearFieldInteractionTable, IdentityBuildCertificate]:
    """Build a near-field table and its :class:`IdentityBuildCertificate`."""
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    t_start = time.perf_counter()
    q, cfg = _validate_order(dim, kernel_type, q_order, config)
    level = _require_int("source_box_level", source_box_level, 0)
    extent = _pos_float("root_extent", root_extent) * 0.5**level
    region, channel = AxisAlignedBox(extent, dim=dim), _channel_for(dim, kernel_type)
    scale_type = _KERNEL_SCALE_TYPES.get((dim, kernel_type))
    table = NearFieldInteractionTable(
        quad_order=q, dim=dim, kernel_type=scale_type,
        sumpy_kernel=_sumpy_kernel_for(dim, kernel_type),
        source_box_extent=extent, dtype=np.float64, progress_bar=False)
    t_table = time.perf_counter()
    filled = _fill_table(table, channel, region, cfg)
    setup, stats = filled.setup, filled.stats
    table.build_method, table.is_built = EXTERNAL_TABLE_BUILD_METHOD, True
    table.build_routing = table.build_fallback_reason = table.builder_revision = None
    for k, v in (("source_box_level", level), ("kernel_type_cached", scale_type)):
        setattr(table, k, v)
    cert = IdentityBuildCertificate(
        q, extent, level, filled.n_entries, filled.plan.route.size,
        filled.plan.route.size * q**dim,
        {name: int(stats[f"rows_{name}"]) for name in ROUTE_NAMES},
        setup.threshold, setup.threshold_uncapped, setup.table_scale,
        setup.amplification, *(int(stats[k]) for k in (
            "max_row_nodes", "max_face_nodes", "faces_recurrence",
            "faces_semianalytic", "faces_skipped")),
        seconds={**filled.seconds,
                 "setup": t_table - t_start + filled.seconds["setup"],
                 "total": time.perf_counter() - t_start},
        dim=dim, kernel_type=kernel_type,
        rows_beyond_budget=(0 if filled.plan.beyond_budget is None
                            else int(np.sum(filled.plan.beyond_budget))))
    for key, val in cert.as_provenance().items():
        setattr(table, f"provenance_{key}", val)
    return table, cert


def register_identity_table(
    manager: NearFieldInteractionTableManager, dim: int, kernel_type: str,
    q_order: int, *, source_box_level: int = 0,
    config: IdentityBuildConfig | None = None,
) -> tuple[TableRequest, IdentityBuildCertificate]:
    """Build an identity table and register it in *manager*'s table cache."""
    from volumential.tables.cache import TableRequest

    _require_supported(dim, kernel_type)
    if (dim, kernel_type) in POWER_IDENTITY_KERNELS:
        raise NotImplementedError(
            f"the table manager has no slot for {kernel_type!r}: build the table "
            "with build_identity_table")
    _, cfg = _validate_order(dim, kernel_type, q_order, config)
    if manager._read_only:
        raise RuntimeError(
            "register_identity_table is not supported in read-only mode")
    table, cert = build_identity_table(
        dim, kernel_type, q_order, source_box_level=source_box_level,
        root_extent=float(manager.root_extent), config=cfg)
    req = TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
    dtype = (np.result_type(np.float64, manager.dtype).type
             if manager._auto_builds_off_duffy(req, {}) else manager.dtype)
    return manager.register_external_table(
        dim, kernel_type, q_order, table, source_box_level=source_box_level,
        provenance=cert.as_provenance(), dtype=dtype), cert
