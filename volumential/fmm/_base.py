# SPDX-License-Identifier: MIT
"""Shared FPND wrangler initialization and PDE-conforming lifecycle helpers."""

from __future__ import annotations

import logging
import warnings
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace as dataclass_replace
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import _WeakCacheSet
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.driver import ExpansionWranglerInterface
from volumential.fmm.list1_fold import (
    List1FoldUnsupportedError,
    validate_list1_fold,
)
from volumential.fmm.list4 import List4UpsamplingMixin
from volumential.fmm.near_field_selection import refuse_near_field_method
from volumential.tables.list1 import (
    build_grouped_orbit_matrices,
    build_grouped_orbit_metadata,
    unpack_single_orbit_matrix,
)
from volumential.tables.mixed import (
    assemble_mixed_screened_tables_for_wrangler,
    validate_screened_mixed_tables,
)
from volumential.tables.orbits import _ARITHMETIC_RECONSTRUCTION_KINDS
from volumential.tables.table import (
    _prepare_table_data_and_entry_map,
    normalize_near_field_tables,
    validate_near_field_tables,
)


if TYPE_CHECKING:
    from volumential.fmm.near_field_manager import NearFieldReport

logger = logging.getLogger(__name__)


class MissingNearFieldWarning(RuntimeWarning):
    """A volume solve skipped List 1 because the solver has no near-field table."""


class ProjectedNearFieldTableWarning(UserWarning):
    """A user-supplied near-field table was projected onto a PDE-conforming basis."""


def warn_missing_near_field(solver_name: str) -> None:
    """Warn that *solver_name* is about to return a potential without List 1."""
    warnings.warn(
        f"{solver_name} was built with near_field_table=None, so this result "
        "leaves out the whole near field (List 1) and is not the volume "
        "potential. pde_conforming='auto' does not replace the table. Pass "
        "near_field_table=..., or, if only the far field is wanted, ask for it "
        "with solve(..., exclude_list1=True).",
        MissingNearFieldWarning, stacklevel=3,
    )


class NearFieldPayloadCacheMixin:
    """Cache prepared near-field table metadata and lazy canonical-orbit unpacks."""

    def _init_nearfield_caches(self, list1_extra_kwargs: Any = None) -> None:
        extra = dict(list1_extra_kwargs or {})
        for key in extra:
            if key != "list1_fold" and "fold" in str(key).lower():
                raise ValueError(
                    f"Unknown fold option {key!r} in list1_extra_kwargs; "
                    "use 'list1_fold'"
                )
        if "list1_fold" in extra:
            extra["list1_fold"] = validate_list1_fold(extra["list1_fold"])
        self.list1_extra_kwargs = extra
        self._table_layout_validation_cache: set[Any] = _WeakCacheSet()
        self._nearfield_device_payload_cache: OrderedDict[Any, dict[str, Any]] = (
            OrderedDict()
        )
        self._nearfield_device_payload_cache_max = 16

    def _get_cached_nearfield_payload(
        self, cache_key: Any, queue: Any, table0: Any,
        near_field_tables: Any, eval_dtype: Any,
    ) -> dict[str, Any]:
        _ = queue
        if getattr(self, "potential_kind", 1) == 2:
            ext_sig = []
            for tbl in near_field_tables:
                v = np.asarray(tbl.kernel_exterior_normalizers)
                if (
                    v.shape != (tbl.n_q_points,) or not np.all(np.isfinite(v))
                    or np.any(v.imag != 0) or np.any(v.real <= 0)
                ):
                    raise ValueError(
                        "fractional evaluation requires positive exterior "
                        "normalizers; call build_kernel_exterior_normalizer_table"
                    )
                ext_sig.append((v.dtype.str, v.tobytes()))
            cache_key = (cache_key, tuple(ext_sig))
        cached = self._nearfield_device_payload_cache.get(cache_key)
        if cached is not None:
            self._nearfield_device_payload_cache.move_to_end(cache_key)
            return cached

        nums = {cvc for vec in table0.interaction_case_vecs for cvc in vec}
        base, shift = max(nums) - min(nums) + 1, -min(nums)
        td, mn, en, eids, escs, rinfo = _prepare_table_data_and_entry_map(
            near_field_tables
        )
        rinfo = {
            k: v for k, v in rinfo.items()
            if k not in ("layout_entry_ids", "layout_entry_scales")
        }
        rkind, itemsize = rinfo["kind"], np.dtype(eval_dtype).itemsize
        did_b, dsc_b = int(eids.nbytes), int(escs.size * itemsize)
        td, mn, en = (a.astype(eval_dtype, copy=False) for a in (td, mn, en))

        sym_host = None
        if rkind == "dense":
            sm = table0._get_online_symmetry_maps()
            mcs = sm.get("mode_case_scale")
            if mcs is None:
                mcs = np.ones((table0.n_q_points, table0.n_cases), np.int8)
            escs = escs.astype(eval_dtype, copy=False)
            sym_host = {
                "mode_qpoint_map": np.asarray(sm["mode_qpoint_map"], np.int32),
                "mode_case_map": np.asarray(sm["mode_case_map"], np.int32),
                "mode_case_scale": np.asarray(mcs, eval_dtype),
            }
        shapes: dict[str, Any] = {
            "n_tables": len(near_field_tables), "quad_order": table0.quad_order,
            "n_q_points": table0.n_q_points, "n_cases": table0.n_cases,
            "n_table_entries": td.shape[1], "reconstruction_kind": rkind,
        }
        if rkind in _ARITHMETIC_RECONSTRUCTION_KINDS:
            shapes["n_arithmetic_case_orbits"] = int(rinfo["n_case_orbits"])
        rep_cnt = int(rinfo.get("representative_entry_count", td.shape[1]))
        meta_b = int(rinfo["metadata_bytes"])
        diag = {
            "kind": rkind, "online_value_bytes": int(td.nbytes),
            "representative_value_bytes": rep_cnt * len(near_field_tables) * itemsize,
            "generated_reconstruction_metadata_bytes": meta_b,
            "normalizer_auxiliary_bytes": int(mn.nbytes + en.nbytes),
            "value_dense_block_equivalents": float(td.shape[1] / table0.n_pairs),
            "dense_entry_id_bytes": did_b, "dense_entry_scale_bytes": dsc_b,
            "dense_metadata_bytes": did_b + dsc_b,
            "generated_metadata_bytes": meta_b,
            "generated_sign_correction_count": int(rinfo.get("sign_correction_count", 0)),
            "sign_convention_conflict_count": int(
                rinfo.get("sign_convention_conflict_count", 0)
            ),
            "unused_arithmetic_layout_entries": int(
                rinfo.get("unused_layout_entry_count", 0)
            ),
        }
        entry: dict[str, Any] = {}

        def _meta() -> Any:
            if "orbit_metadata" not in entry:
                entry["orbit_metadata"] = build_grouped_orbit_metadata(
                    table0, int(td.shape[0]), base, shift
                )
            return entry["orbit_metadata"]

        def _unpack(tlev: int, oid: int) -> np.ndarray:
            full = entry.get("grouped_orbit_matrices")
            if full is not None:
                return full.canonical_matrices[int(tlev), int(oid)]
            return unpack_single_orbit_matrix(
                td, _meta(), int(tlev), int(oid), rinfo, eids, escs, sym_host
            )

        def _grouped() -> Any:
            if "grouped_orbit_matrices" not in entry:
                entry["grouped_orbit_matrices"] = build_grouped_orbit_matrices(
                    table0, td, mn, en, rinfo, eids, escs, sym_host, base, shift
                )
            return entry["grouped_orbit_matrices"]

        entry.update({
            "base": base, "shift": shift, "table_data_shapes": shapes,
            "reconstruction_diagnostics": diag, "get_orbit_metadata": _meta,
            "unpack_orbit_matrix": _unpack, "get_grouped_orbit_matrices": _grouped,
        })
        self._nearfield_device_payload_cache[cache_key] = entry
        while (
            len(self._nearfield_device_payload_cache)
            > self._nearfield_device_payload_cache_max
        ):
            self._nearfield_device_payload_cache.popitem(last=False)
        return entry

    @staticmethod
    def _build_graded_dense_fold(**kwargs: Any) -> Any:
        from volumential.fmm._list1_graded_fold import GradedDenseFold

        return GradedDenseFold.from_orbit_data(**kwargs)


class _FPNDWranglerBase(
    ExpansionWranglerInterface, NearFieldPayloadCacheMixin, List4UpsamplingMixin,
):
    """Shared base for Sumpy and FMMLib FPND volume expansion wranglers."""

    if TYPE_CHECKING:
        tree_indep: Any

    def _init_nearfield_and_list4(
        self, *, near_field_table: Any, tree: Any, traversal: Any, queue: Any,
        source_extra_kwargs: dict[str, Any] | None,
        kernel_extra_kwargs: dict[str, Any] | None,
        list1_extra_kwargs: dict[str, Any] | None,
        list4_upsampling: Any, assemble_mixed_screened: bool = False,
    ) -> None:
        self.near_field_table, self.n_tables = normalize_near_field_tables(
            self.tree_indep.target_kernels, near_field_table
        )
        self._init_list4_upsampling(list4_upsampling, tree.dimensions)
        if assemble_mixed_screened:
            self.screened_mixed_split = False
            mixed = assemble_mixed_screened_tables_for_wrangler(
                self, source_extra_kwargs, kernel_extra_kwargs
            )
            if mixed is not None:
                self.near_field_table = mixed
                self.n_tables = {n: len(t) for n, t in mixed.items()}
                self.screened_mixed_split = True
                list1_extra_kwargs = dict(
                    list1_extra_kwargs or {}, infer_kernel_scaling=False,
                    kernel_scaling_code="1.0", kernel_displacement_code="0.0",
                )
        validate_screened_mixed_tables(
            self.near_field_table, kernel_extra_kwargs, tree, traversal,
            queue, source_extra_kwargs,
        )
        self.root_table_source_box_extent, self.table_starting_level = (
            validate_near_field_tables(
                self.tree_indep.target_kernels, self.near_field_table,
                self.n_tables, self.quad_order, tree,
            )
        )
        self._init_nearfield_caches(list1_extra_kwargs)

    def _validate_plain_list1_fold(self) -> None:
        if self.list1_extra_kwargs.get("list1_fold") is not True:
            return
        dim = int(self.tree.dimensions)
        l1_be = self.list1_extra_kwargs.get("list1_backend", "auto")
        l1_tr = self.list1_extra_kwargs.get("list1_transform", "auto")
        checks = (
            (dim != 3, f"requires dim=3, got dim={dim}"),
            (int(getattr(self, "potential_kind", 1)) != 1, "requires potential_kind=1"),
            (l1_be != "auto", f"requires list1_backend='auto', got {l1_be!r}"),
            (l1_tr != "auto", f"requires list1_transform='auto', got {l1_tr!r}"),
            (not native_c_available(), "needs a working C99 compiler"),
        )
        for bad, msg in checks:
            if bad:
                raise List1FoldUnsupportedError(
                    f"list1_fold=True on plain List 1 {msg}"
                )

    def _init_pde_conforming(
        self, pde_conforming: Any, engine_cls: type, *,
        backend_label: str, was_auto: bool | None = None,
    ) -> None:
        from volumential.fmm.pde_conforming.config import (
            normalize_pde_conforming_config,
        )

        self._pde_conforming_arg = pde_conforming
        self._pde_conforming_auto = (
            (pde_conforming == "auto") if was_auto is None else bool(was_auto)
        )
        l1_be = self.list1_extra_kwargs.get("list1_backend", "auto")
        l1_fold = self.list1_extra_kwargs.get("list1_fold", "auto")
        if self._pde_conforming_auto:
            min_q = 4 if int(self.tree.dimensions) == 3 else 3
            if l1_be != "auto" or l1_fold is True:
                self.pde_conforming = None
            elif pde_conforming == "auto":
                self.pde_conforming = (
                    normalize_pde_conforming_config(True)
                    if int(self.quad_order) >= min_q else None
                )
            else:
                self.pde_conforming = normalize_pde_conforming_config(pde_conforming)
            if self.pde_conforming is not None and l1_fold is False:
                self.pde_conforming = dataclass_replace(
                    self.pde_conforming, list1_fold=False
                )
        else:
            self.pde_conforming = normalize_pde_conforming_config(pde_conforming)
            if self.pde_conforming is not None and l1_fold is True:
                if self.pde_conforming.list1_fold is False:
                    raise ValueError(
                        "conflicting list1_fold settings between "
                        "pde_conforming and list1_extra_kwargs"
                    )
                if self.pde_conforming.list1_fold == "auto":
                    self.pde_conforming = dataclass_replace(
                        self.pde_conforming, list1_fold=True
                    )
        self._pde_conforming_engine: Any = None
        self._pde_defer_list1_decode = self._pde_driver_pass_active = False
        self._driver_skip_empty_stage_alloc = self._last_stage_zero = False
        if self.pde_conforming is None:
            self._validate_plain_list1_fold()
            return
        ok, reason = engine_cls.check_compatibility(self)
        self.pde_conforming_refusal = None if ok else reason
        if ok:
            self._pde_conforming_engine = engine_cls(self, self.pde_conforming)
            if self._pde_conforming_auto and getattr(self, "near_field_table", None):
                warnings.warn(
                    f"{backend_label} is projecting the user-supplied "
                    "near_field_table onto a PDE-conforming basis by default "
                    "(pde_conforming='auto'), which assumes a resolved density "
                    "and modifies the supplied table. Pass pde_conforming=False "
                    "to apply the supplied table verbatim (optionally with "
                    "list1_extra_kwargs={'list1_fold': True} for exact dense "
                    "folding), or pass pde_conforming=True to silence this warning.",
                    ProjectedNearFieldTableWarning, stacklevel=3,
                )
            return
        if not self._pde_conforming_auto:
            logger.info("pde_conforming fallback on %s: %s", backend_label, reason)
        if not self.pde_conforming.allow_fallback:
            raise refuse_near_field_method(
                "folded_pde" if self.pde_conforming.list1_fold is True else "pde",
                reason, ("plain",),
            )
        if self.pde_conforming.list1_fold is True:
            raise List1FoldUnsupportedError(
                f"list1_fold=True not supported for this setup: {reason}"
            )
        self._validate_plain_list1_fold()

    @property
    def list1_fold_plans(self) -> tuple[Any, ...]:
        """Return active List 1 fold plans built on this wrangler."""
        plans: list[Any] = []
        eng = getattr(self, "_pde_conforming_engine", None)
        if eng is not None:
            for st in getattr(eng, "_target_states", ()):
                fold = getattr(getattr(st, "orbit_plan", None), "_list1_fold", None)
                if fold is not None:
                    plans.append(fold)
        for key, val in getattr(self, "_list1_canon_executors", {}).items():
            if isinstance(key, tuple) and key and key[0] == "list1_graded_fold":
                plans.append(val)
        return tuple(plans)

    @property
    def list1_fold_plan(self) -> Any:
        """Return the active List 1 fold plan, or ``None`` if inactive."""
        plans = self.list1_fold_plans
        return plans[-1] if plans else None

    def _matches_traversal_array(self, arr: Any, ref: Any) -> bool:
        if arr is ref:
            return True
        if getattr(arr, "shape", None) != getattr(ref, "shape", None):
            return False
        q = getattr(self, "queue", None)
        a = np.asarray(arr.get(queue=q) if hasattr(arr, "get") else arr)
        b = np.asarray(ref.get(queue=q) if hasattr(ref, "get") else ref)
        return a.shape == b.shape and bool(np.array_equal(a, b))

    def _pde_matches_traversal(self, *pairs: tuple[Any, Any]) -> bool:
        return (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and all(self._matches_traversal_array(a, b) for a, b in pairs)
        )

    def near_field_report(self) -> NearFieldReport:
        """Return which near-field method this wrangler uses, why, and its cost."""
        from volumential.fmm.near_field_manager import wrangler_near_field_report

        return wrangler_near_field_report(self)

    def _pde_conforming_active(self) -> bool:
        if self._pde_conforming_engine is None:
            return False
        if self._pde_conforming_auto and (
            self.list1_extra_kwargs.get("list1_backend", "auto") != "auto"
            or self.list1_extra_kwargs.get("list1_fold") is True
        ):
            return False
        return bool(self._pde_conforming_engine.ensure_ready())

    @contextmanager
    def fmm_pass_context(
        self, *, direct_evaluation: bool, list1_only: bool, n_fields: int,
        check_finite: bool, canonical_src_weights: bool = False,
    ) -> Iterator[None]:
        """Manage transient PDE-conforming state across a single driver pass."""
        engine = self._pde_conforming_engine if self._pde_conforming_active() else None
        self._driver_skip_empty_stage_alloc = True
        if engine is None:
            try:
                yield
            finally:
                self._driver_skip_empty_stage_alloc = False
            return
        active = not direct_evaluation and not list1_only and n_fields == 1
        engine.clear_transient_state()
        self._pde_driver_pass_active = active
        self._pde_defer_list1_decode = active and not check_finite
        self._pde_canonical_src_weights = active and canonical_src_weights
        try:
            yield
        finally:
            self._driver_skip_empty_stage_alloc = False
            self._pde_driver_pass_active = False
            self._pde_defer_list1_decode = False
            self._pde_canonical_src_weights = False
            engine.clear_transient_state()


__all__ = [
    "MissingNearFieldWarning", "NearFieldPayloadCacheMixin",
    "ProjectedNearFieldTableWarning", "_FPNDWranglerBase",
]
