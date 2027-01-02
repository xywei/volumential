# SPDX-License-Identifier: MIT
"""Tables of the near-field methods, built on first use."""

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

_TABLE_OF_METHOD: dict[NearFieldMethod, FactoringMode | Literal["sog"]] = {
    "folded_pde": "pde_conforming", "pde": "pde_conforming",
    "folded_svd": "exact_orbit", "svd": "exact_orbit", "sog": "sog",
}
_MIN_DISK_CACHE_QUAD_ORDER = 10
_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[Any, ...], tuple[List1FactoredTable | List1SOGTable, float]] = {}


@dataclass(frozen=True)
class NearFieldTable:
    """A built near-field table together with scale and cache telemetry."""

    table: List1FactoredTable | List1SOGTable
    scale: float
    build_s: float
    from_cache: bool


@dataclass(frozen=True)
class NearFieldReport:
    """Summary of the near-field method in use, its rationale, and memory."""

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
            parts = [f"tables {self.table_bytes / 1e6:.2f} MB"]
            if self.work_bytes is not None:
                parts.append(
                    f"copies and work arrays {self.work_bytes / 1e6:.2f} MB"
                )
            if self.build_s is not None:
                parts.append(f"built in {self.build_s:.2g} s")
            line = ", ".join(parts)
            lines.append(f"{line} (found in the cache)" if self.from_cache else line)
        elif not self.built:
            lines.append("tables are not built yet")
        return "\n".join(
            [*lines, *(f"not {a.method!r}: {a.reason}" for a in self.alternatives)]
        )


def clear_near_field_cache() -> None:
    """Forget all tables that managers built in this process."""
    with _CACHE_LOCK:
        _CACHE.clear()


class NearFieldManager:
    """Tables of the near-field methods for one uniform 3D problem."""

    def __init__(
        self, quad_order: int, *, kernel: Literal["laplace", "yukawa"] = "laplace",
        kappa: float = 0.0, box_extent: float = 1.0, tol: float = 1.0e-9,
        use_cache: bool = True,
    ) -> None:
        if kernel not in ("laplace", "yukawa"):
            raise ValueError(f"kernel must be 'laplace' or 'yukawa', got {kernel!r}")
        self.quad_order = int(quad_order)
        self.kernel: Literal["laplace", "yukawa"] = kernel
        self.kappa = 0.0 if kernel == "laplace" else float(kappa)
        self.box_extent, self.tol = float(box_extent), float(tol)
        self.use_cache = bool(use_cache)
        self._tables: dict[str, NearFieldTable] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _family(method: NearFieldMethod) -> FactoringMode | Literal["sog"]:
        family = _TABLE_OF_METHOD.get(method)
        if family is None:
            names = ", ".join(repr(m) for m in _TABLE_OF_METHOD)
            raise NearFieldUnsupportedError(
                f"no table for near-field method {method!r}; supported: {names}"
            )
        return family

    def is_built(self, method: NearFieldMethod) -> bool:
        """Return whether this manager holds the table of *method*."""
        return self._family(method) in self._tables

    def get(self, method: NearFieldMethod) -> NearFieldTable:
        """Return the table of *method*; build it if it does not exist yet."""
        family = self._family(method)
        with self._lock:
            if family not in self._tables:
                self._tables[family] = self._find_or_build(family)
            return self._tables[family]

    def _find_or_build(
        self, family: FactoringMode | Literal["sog"]
    ) -> NearFieldTable:
        extent, scale = (
            (1.0, self.box_extent**2)
            if self.kernel == "laplace" else (self.box_extent, 1.0)
        )
        key: tuple[Any, ...] = (
            family, self.kernel, self.quad_order, f"{self.kappa * extent:.12g}",
            f"{extent:.12g}", *((self.tol,) if family == "sog" else ()),
        )
        if self.use_cache:
            with _CACHE_LOCK:
                cached = _CACHE.get(key)
            if cached is not None:
                return NearFieldTable(cached[0], scale, cached[1], from_cache=True)
        t0 = time.perf_counter()
        table = self._load_or_build_disk(family, extent)
        elapsed = time.perf_counter() - t0
        if self.use_cache:
            with _CACHE_LOCK:
                table, elapsed = _CACHE.setdefault(key, (table, elapsed))
        return NearFieldTable(table, scale, elapsed, from_cache=False)

    def _load_or_build_disk(
        self, family: FactoringMode | Literal["sog"], extent: float
    ) -> List1FactoredTable | List1SOGTable:
        if family == "sog":
            return build_list1_sog_table(List1SOGConfig(
                quad_order=self.quad_order, kernel=self.kernel,
                param=self.kappa, box_extent=extent, tol=self.tol,
            ))
        cfg = List1FactoredConfig(
            quad_order=self.quad_order, kernel=self.kernel, param=self.kappa,
            box_extent=extent, factoring_mode=family,
        )
        if not self.use_cache or self.quad_order < _MIN_DISK_CACHE_QUAD_ORDER:
            return build_list1_factored_table(cfg)
        from volumential.fmm.list1_factored_table import _default_harm_deg_3d
        from volumential.fmm.pde_conforming._projected_cache import (
            ProjectedTableCache,
            ProjectedTableKey,
            get_use_projected_cache,
        )

        if not get_use_projected_cache():
            return build_list1_factored_table(cfg)
        hdeg = (
            _default_harm_deg_3d(self.quad_order)
            if family == "pde_conforming" else 0
        )
        pt_key = ProjectedTableKey(
            pde_key=f"list1_factored:{family}:{self.kernel}", dim=3,
            q=self.quad_order, harm_deg=hdeg, dtype="float64",
            extra_key=(
                ("kappa_h", f"{self.kappa * extent:.12g}"),
                ("extent", f"{extent:.12g}"), ("strip_muted", cfg.strip_muted),
                ("svd_tol", cfg.svd_tol), ("svd_rank_ratio", cfg.svd_rank_ratio),
            ),
        )
        disk = ProjectedTableCache(use_projected_cache=True)
        cached = disk.load(pt_key)
        if cached is not None:
            with contextlib.suppress(KeyError, ValueError, TypeError):
                return List1FactoredTable.from_projected_payload(cfg, cached)
        table = build_list1_factored_table(cfg)
        with contextlib.suppress(OSError):
            disk.save(pt_key, table.to_projected_payload())
        return table

    def memory_bytes(
        self, method: NearFieldMethod, *, work_arrays: Any = ()
    ) -> tuple[int, int] | None:
        """Return ``(table, copies and work)`` bytes, ``None`` before the build."""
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
        self, choice: NearFieldChoice, *, work_arrays: Any = (), work_bytes: int = 0
    ) -> NearFieldReport:
        """Report on ``choice.method``."""
        mem = self.memory_bytes(choice.method, work_arrays=work_arrays)
        entry = self._tables.get(self._family(choice.method))
        return NearFieldReport(
            choice.method, choice.requested, choice.rationale, entry is not None,
            None if mem is None else mem[0],
            None if mem is None else mem[1] + work_bytes,
            None if entry is None else entry.build_s,
            entry is not None and entry.from_cache, choice.alternatives,
        )


def _plain_table_bytes(wrangler: Any) -> int | None:
    seen: dict[int, int] = {}
    for tables in wrangler.near_field_table.values():
        for table in tables:
            data = getattr(table, "data", None)
            if data is None:
                return None
            seen[id(data)] = int(data.nbytes)
    return sum(seen.values())


def wrangler_near_field_report(wrangler: Any) -> NearFieldReport:
    """Report the near-field method that *wrangler* uses now."""
    choice: NearFieldChoice | None = getattr(wrangler, "near_field_choice", None)
    engine = getattr(wrangler, "_pde_conforming_engine", None)
    req = "auto" if choice is None else choice.requested
    alts = () if choice is None else choice.alternatives
    planned = None if choice is None else choice.method
    fallback = None if engine is None else engine.fallback_reason
    if getattr(wrangler, "near_field_table", None) is None:
        return NearFieldReport(
            "plain", req,
            "no near-field table was given, so there is no near field", False,
        )
    if engine is None or fallback is not None:
        method: NearFieldMethod = "plain"
        why = f"{method!r}: the full near-field table"
        if fallback is not None:
            why += f", because the compressed one was refused ({fallback})"
        elif choice is not None and planned == method:
            why = choice.rationale
        elif planned is not None:
            reason = getattr(wrangler, "pde_conforming_refusal", None)
            why += (
                ", because another List 1 backend was asked for" if reason is None
                else f", because the compressed one does not support this ({reason})"
            )
        return NearFieldReport(
            method, req, why, True, _plain_table_bytes(wrangler), 0,
            alternatives=tuple(a for a in alts if a.method != method),
        )
    ready = bool(engine._setup_done)
    method = (
        ("folded_pde" if engine.uses_folded_list1 else "pde")
        if ready else ("pde" if planned in (None, "plain") else planned)
    )
    why = (
        choice.rationale if choice is not None and method == planned
        else f"{method!r}: the PDE-conforming engine of this wrangler chose it"
    )
    return NearFieldReport(
        method, req, why, ready,
        int(engine.table_bytes) if ready else None,
        int(engine.list1_fold_bytes) if ready else None,
        engine.setup_s if ready else None,
        alternatives=tuple(a for a in alts if a.method != method),
    )


__all__ = [
    "NearFieldManager", "NearFieldReport", "NearFieldTable",
    "clear_near_field_cache", "wrangler_near_field_report",
]
