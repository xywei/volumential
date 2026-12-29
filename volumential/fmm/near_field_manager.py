# SPDX-License-Identifier: MIT
"""Tables of the near-field methods, built on first use.

:class:`NearFieldManager` holds the tables of one uniform 3D problem. It builds
a table when it is asked for and not before, keeps it for the process, and
reports build time and memory. The folded and the unfolded method of a pair use
the same table, and for the Laplace kernel all box sizes share one.

:func:`wrangler_near_field_report` gives the same report for the wranglers of
:func:`~volumential.fmm.driver.make_volume_fmm_wrangler`. Their full tables come
from :class:`~volumential.tables.cache.NearFieldInteractionTableManager`, and
their compressed tables live in the PDE-conforming engine.
"""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from volumential.fmm._array_memory import retained_bytes
from volumential.fmm.list1_factored_table import (
    FactoringMode,
    List1FactoredConfig,
    List1FactoredTable,
    build_list1_factored_table,
)
from volumential.fmm.list1_sog_table import (
    List1SOGConfig,
    List1SOGTable,
    build_list1_sog_table,
)
from volumential.fmm.near_field_selection import (
    NEAR_FIELD_REGISTRY,
    NearFieldAlternative,
    NearFieldMethod,
    NearFieldUnsupportedError,
)


if TYPE_CHECKING:
    from volumential.fmm.near_field_selection import NearFieldChoice


#: The table families of the uniform solver.
_TABLE_OF_METHOD: dict[NearFieldMethod, FactoringMode | Literal["sog"]] = {
    "folded_pde": "pde_conforming",
    "pde": "pde_conforming",
    "folded_svd": "exact_orbit",
    "svd": "exact_orbit",
    "sog": "sog",
}


@dataclass(frozen=True)
class NearFieldTable:
    """A built table.

    :arg table: The table, on a box of the size that it was built for.
    :arg scale: Factor for the potential on the boxes of the problem.
    :arg build_s: Seconds that the build took, also if it was found in the cache.
    :arg from_cache: Whether it was found in the cache of this process.
    """

    table: List1FactoredTable | List1SOGTable
    scale: float
    build_s: float
    from_cache: bool


@dataclass(frozen=True)
class NearFieldReport:
    """What the near field uses.

    :arg method: The method in use.
    :arg requested: The option ``near_field`` that led to it.
    :arg rationale: Why it is in use, in words.
    :arg built: Whether its tables exist yet. The wranglers build them in the
        first pass.
    :arg table_bytes: Memory of its tables; ``None`` if they are not built.
    :arg work_bytes: Memory that it keeps next to them, such as folded copies and
        work arrays. Part of it is allocated in the first solve.
    :arg build_s: Seconds of the table build, ``None`` if it was not timed.
    :arg from_cache: Whether the table was found in the cache of this process.
    :arg alternatives: The other methods and why they were not taken.
    """

    method: NearFieldMethod
    requested: str
    rationale: str
    built: bool
    table_bytes: int | None = None
    work_bytes: int | None = None
    build_s: float | None = None
    from_cache: bool = False
    alternatives: tuple[NearFieldAlternative, ...] = ()

    def __str__(self) -> str:
        """Return the report as a few lines of text."""
        lines = [f"near field: {self.rationale}"]
        if self.built and self.table_bytes is not None:
            size = f"tables {self.table_bytes / 1e6:.2f} MB"
            if self.work_bytes is not None:
                size += f", copies and work arrays {self.work_bytes / 1e6:.2f} MB"
            if self.build_s is not None:
                size += f", built in {self.build_s:.2g} s"
            if self.from_cache:
                size += " (found in the cache)"
            lines.append(size)
        elif not self.built:
            lines.append("tables are not built yet")
        lines += [f"not {alt.method!r}: {alt.reason}" for alt in self.alternatives]
        return "\n".join(lines)


#: Minimum quadrature order persisted to the on-disk projected table cache.
#: Smaller orders (``q < 10``) build in milliseconds in memory.
_MIN_DISK_CACHE_QUAD_ORDER = 10

_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[Any, ...], tuple[List1FactoredTable | List1SOGTable, float]] = {}


def clear_near_field_cache() -> None:
    """Forget all tables that managers built in this process."""
    with _CACHE_LOCK:
        _CACHE.clear()


class NearFieldManager:
    """Tables of the near-field methods for one uniform 3D problem.

    :arg kernel: ``"laplace"`` or ``"yukawa"``.
    :arg kappa: Screening parameter of the Yukawa kernel.
    :arg box_extent: Side length of a leaf box.
    :arg tol: Tolerance of the sum of Gaussians. The other tables do not use it.
    :arg use_cache: Share tables with other managers of this process.
    """

    def __init__(
        self,
        quad_order: int,
        *,
        kernel: Literal["laplace", "yukawa"] = "laplace",
        kappa: float = 0.0,
        box_extent: float = 1.0,
        tol: float = 1.0e-9,
        use_cache: bool = True,
    ) -> None:
        if kernel not in ("laplace", "yukawa"):
            raise ValueError(f"kernel must be 'laplace' or 'yukawa', got {kernel!r}")
        self.quad_order = int(quad_order)
        self.kernel: Literal["laplace", "yukawa"] = kernel
        self.kappa = 0.0 if kernel == "laplace" else float(kappa)
        self.box_extent = float(box_extent)
        self.tol = float(tol)
        self.use_cache = bool(use_cache)
        self._tables: dict[str, NearFieldTable] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _family(method: NearFieldMethod) -> FactoringMode | Literal["sog"]:
        family = _TABLE_OF_METHOD.get(method)
        if family is None:
            names = ", ".join(repr(m) for m in _TABLE_OF_METHOD)
            raise NearFieldUnsupportedError(
                f"the uniform solver has no table for near-field method {method!r}; "
                f"supported: {names}"
            )
        return family

    def is_built(self, method: NearFieldMethod) -> bool:
        """Return whether this manager holds the table of *method*."""
        return self._family(method) in self._tables

    def get(self, method: NearFieldMethod) -> NearFieldTable:
        """Return the table of *method*; build it if it does not exist yet."""
        family = self._family(method)
        with self._lock:
            entry = self._tables.get(family)
            if entry is None:
                entry = self._tables[family] = self._find_or_build(family)
            return entry

    def _find_or_build(
        self, family: FactoringMode | Literal["sog"]
    ) -> NearFieldTable:
        # The Laplace operator scales as the square of the box size, so one table
        # on the unit box serves all levels.
        homogeneous = self.kernel == "laplace"
        extent = 1.0 if homogeneous else self.box_extent
        scale = self.box_extent**2 if homogeneous else 1.0
        key: tuple[Any, ...] = (
            family,
            self.kernel,
            self.quad_order,
            f"{self.kappa * extent:.12g}",
            f"{extent:.12g}",
        )
        if family == "sog":
            # Not rounded: a table may be less accurate than a stricter request.
            key = (*key, self.tol)
        if self.use_cache:
            with _CACHE_LOCK:
                cached = _CACHE.get(key)
            if cached is not None:
                return NearFieldTable(cached[0], scale, cached[1], from_cache=True)
        start = time.perf_counter()
        table = self._load_or_build_disk(family, extent)
        elapsed = time.perf_counter() - start
        if self.use_cache:
            with _CACHE_LOCK:
                table, elapsed = _CACHE.setdefault(key, (table, elapsed))
        return NearFieldTable(table, scale, elapsed, from_cache=False)

    def _load_or_build_disk(
        self, family: FactoringMode | Literal["sog"], extent: float
    ) -> List1FactoredTable | List1SOGTable:
        """Reuse the existing atomic projected-table disk cache."""
        if (
            not self.use_cache
            or family == "sog"
            or self.quad_order < _MIN_DISK_CACHE_QUAD_ORDER
        ):
            return self._build(family, extent)
        from volumential.fmm.list1_factored_table import _default_harm_deg_3d
        from volumential.fmm.pde_conforming._projected_cache import (
            ProjectedTableCache,
            ProjectedTableKey,
            get_use_projected_cache,
        )

        if not get_use_projected_cache():
            return self._build(family, extent)

        cfg = List1FactoredConfig(
            quad_order=self.quad_order,
            kernel=self.kernel,
            param=self.kappa,
            box_extent=extent,
            factoring_mode=family,
        )
        eff_hd = (
            _default_harm_deg_3d(self.quad_order)
            if family == "pde_conforming"
            else 0
        )
        pt_key = ProjectedTableKey(
            pde_key=f"list1_factored:{family}:{self.kernel}",
            dim=3,
            q=self.quad_order,
            harm_deg=eff_hd,
            dtype="float64",
            extra_key=(
                ("kappa_h", f"{self.kappa * extent:.12g}"),
                ("extent", f"{extent:.12g}"),
                ("strip_muted", cfg.strip_muted),
                ("svd_tol", cfg.svd_tol),
                ("svd_rank_ratio", cfg.svd_rank_ratio),
            ),
        )
        disk_cache = ProjectedTableCache(use_projected_cache=True)
        cached = disk_cache.load(pt_key)
        if cached is not None:
            try:
                return List1FactoredTable.from_projected_payload(cfg, cached)
            except (KeyError, ValueError, TypeError):
                pass
        table = build_list1_factored_table(cfg)
        with contextlib.suppress(OSError):
            disk_cache.save(pt_key, table.to_projected_payload())
        return table

    def _build(
        self, family: FactoringMode | Literal["sog"], extent: float
    ) -> List1FactoredTable | List1SOGTable:
        if family == "sog":
            return build_list1_sog_table(
                List1SOGConfig(
                    quad_order=self.quad_order,
                    kernel=self.kernel,
                    param=self.kappa,
                    box_extent=extent,
                    tol=self.tol,
                )
            )
        return build_list1_factored_table(
            List1FactoredConfig(
                quad_order=self.quad_order,
                kernel=self.kernel,
                param=self.kappa,
                box_extent=extent,
                factoring_mode=family,
            )
        )

    def memory_bytes(
        self, method: NearFieldMethod, *, work_arrays: Any = ()
    ) -> tuple[int, int] | None:
        """Return ``(table, copies and work)`` bytes, ``None`` before the build.

        This counts every array that the table and *work_arrays* hold now, each
        array once. Both methods of a pair share the table, and only the folded
        one counts the folded copies.
        """
        entry = self._tables.get(self._family(method))
        if entry is None:
            return None
        parts = dict(vars(entry.table))
        folds = parts.pop("_grid_folds", None)
        seen: set[int] = set()
        table = retained_bytes(*parts.values(), seen=seen)
        if NEAR_FIELD_REGISTRY[method].folded:
            work_arrays = (*work_arrays, folds)
        return table, retained_bytes(*work_arrays, seen=seen)

    def report(
        self,
        choice: NearFieldChoice,
        *,
        work_arrays: Any = (),
        work_bytes: int = 0,
    ) -> NearFieldReport:
        """Report on ``choice.method``.

        :arg work_arrays: Arrays, or tuples and dictionaries of them, that the
            solver keeps for this method.
        :arg work_bytes: Bytes of arrays that live only during an apply.
        """
        mem = self.memory_bytes(choice.method, work_arrays=work_arrays)
        entry = self._tables.get(self._family(choice.method))
        return NearFieldReport(
            method=choice.method,
            requested=choice.requested,
            rationale=choice.rationale,
            built=entry is not None,
            table_bytes=None if mem is None else mem[0],
            work_bytes=None if mem is None else mem[1] + work_bytes,
            build_s=None if entry is None else entry.build_s,
            from_cache=entry is not None and entry.from_cache,
            alternatives=choice.alternatives,
        )


def _plain_table_bytes(wrangler: Any) -> int | None:
    """Return the bytes of the distinct tables that a wrangler was given."""
    seen: dict[int, int] = {}
    for tables in wrangler.near_field_table.values():
        for table in tables:
            data = getattr(table, "data", None)
            if data is None:
                return None
            seen[id(data)] = int(data.nbytes)
    return sum(seen.values())


def wrangler_near_field_report(wrangler: Any) -> NearFieldReport:
    """Report the near-field method that *wrangler* uses now.

    The compressed tables are built in the first pass. Until then the report
    names the method that is planned. If the engine then falls back to the plain
    tables, which ``near_field="auto"`` allows, the report says so.
    """
    choice: NearFieldChoice | None = getattr(wrangler, "near_field_choice", None)
    engine = getattr(wrangler, "_pde_conforming_engine", None)
    requested = "auto" if choice is None else choice.requested
    alternatives = () if choice is None else choice.alternatives
    planned = None if choice is None else choice.method
    fallback = None if engine is None else engine.fallback_reason
    method: NearFieldMethod
    if getattr(wrangler, "near_field_table", None) is None:
        return NearFieldReport(
            method="plain",
            requested=requested,
            rationale="no near-field table was given, so there is no near field",
            built=False,
        )
    if engine is None or fallback is not None:
        method = "plain"
        rationale = f"{method!r}: the full near-field table"
        if fallback is not None:
            rationale += f", because the compressed one was refused ({fallback})"
        elif choice is not None and planned == method:
            rationale = choice.rationale
        elif planned is not None:
            reason = getattr(wrangler, "pde_conforming_refusal", None)
            if reason is None:
                rationale += ", because another List 1 backend was asked for"
            else:
                rationale += (
                    ", because the compressed one does not support this setup "
                    f"({reason})"
                )
        return NearFieldReport(
            method=method,
            requested=requested,
            rationale=rationale,
            built=True,
            table_bytes=_plain_table_bytes(wrangler),
            work_bytes=0,
            alternatives=tuple(a for a in alternatives if a.method != method),
        )
    ready = bool(engine._setup_done)
    if ready:
        method = "folded_pde" if engine.uses_folded_list1 else "pde"
    elif planned is None or planned == "plain":
        method = "pde"
    else:
        method = planned
    rationale = (
        choice.rationale
        if choice is not None and method == planned
        else f"{method!r}: the PDE-conforming engine of this wrangler chose it"
    )
    return NearFieldReport(
        method=method,
        requested=requested,
        rationale=rationale,
        built=ready,
        table_bytes=int(engine.table_bytes) if ready else None,
        work_bytes=int(engine.list1_fold_bytes) if ready else None,
        build_s=engine.setup_s if ready else None,
        alternatives=tuple(a for a in alternatives if a.method != method),
    )


__all__ = [
    "NearFieldManager",
    "NearFieldReport",
    "NearFieldTable",
    "clear_near_field_cache",
    "wrangler_near_field_report",
]
