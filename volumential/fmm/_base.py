# SPDX-License-Identifier: MIT
"""Shared FPND wrangler initialization and PDE-conforming lifecycle helpers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
import logging
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np

from volumential._runtime.device import _WeakCacheSet
from volumential.fmm.driver import ExpansionWranglerInterface
from volumential.fmm.list1_fold import List1FoldUnsupportedError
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
    """Warn that *solver_name* is about to return a potential without its List 1 part."""
    warnings.warn(
        f"{solver_name} was built with near_field_table=None, so this result "
        "leaves out the whole near field (List 1) and is not the volume "
        "potential. pde_conforming='auto' does not replace the table. Pass "
        "near_field_table=..., or, if only the far field is wanted, ask for it "
        "with solve(..., exclude_list1=True).",
        MissingNearFieldWarning,
        stacklevel=3,
    )


class NearFieldPayloadCacheMixin:
    """Cache prepared near-field table metadata and lazy canonical-orbit unpacks.

    Expects the host class to provide ``_nearfield_device_payload_cache`` (an
    :class:`collections.OrderedDict`) and
    ``_nearfield_device_payload_cache_max``.
    """

    def _init_nearfield_caches(self, list1_extra_kwargs=None) -> None:
        """Initialize List 1 layout-validation and table-payload LRU caches."""
        self.list1_extra_kwargs = dict(list1_extra_kwargs) if list1_extra_kwargs else {}
        self._table_layout_validation_cache: set[Any] = _WeakCacheSet()
        self._nearfield_device_payload_cache: OrderedDict[Any, dict[str, Any]] = (
            OrderedDict()
        )
        self._nearfield_device_payload_cache_max = 16

    def _get_cached_nearfield_payload(
        self,
        cache_key,
        queue,
        table0,
        near_field_tables,
        eval_dtype,
    ):
        """Return a cached near-field payload for *near_field_tables*.

        Unpacks host metadata and lazily constructs canonical-orbit matrices on
        demand via ``payload["get_grouped_orbit_matrices"]()`` without eagerly
        uploading obsolete legacy GPU buffers.
        """
        _ = queue
        if getattr(self, "potential_kind", 1) == 2:
            exterior_signature = []
            for table in near_field_tables:
                values = np.asarray(table.kernel_exterior_normalizers)
                if (
                    values.shape != (table.n_q_points,)
                    or not np.all(np.isfinite(values))
                    or np.any(values.imag != 0)
                    or np.any(values.real <= 0)
                ):
                    raise ValueError(
                        "fractional evaluation requires a positive exterior normalizer "
                        "at every target; call build_kernel_exterior_normalizer_table"
                    )

                exterior_signature.append((values.dtype.str, values.tobytes()))
            cache_key = (cache_key, tuple(exterior_signature))

        payload = self._nearfield_device_payload_cache.get(cache_key)
        if payload is not None:
            self._nearfield_device_payload_cache.move_to_end(cache_key)
            return payload

        distinct_numbers = set()
        for vec in table0.interaction_case_vecs:
            for cvc in vec:
                distinct_numbers.add(cvc)
        base = len(range(min(distinct_numbers), max(distinct_numbers) + 1))
        shift = -min(distinct_numbers)

        (
            table_data_combined,
            mode_nmlz_combined,
            exterior_mode_nmlz_combined,
            table_entry_ids,
            table_entry_scales,
            reconstruction_info,
        ) = _prepare_table_data_and_entry_map(near_field_tables)

        # The packed values carry the layout; unpacking reads only the
        # per-case descriptors, so the layout arrays are not kept.
        reconstruction_info = {
            key: value
            for key, value in reconstruction_info.items()
            if key not in ("layout_entry_ids", "layout_entry_scales")
        }
        reconstruction_kind = reconstruction_info["kind"]
        dense_id_bytes = int(table_entry_ids.nbytes)
        dense_scale_bytes = int(
            table_entry_scales.size * np.dtype(eval_dtype).itemsize
        )

        if table_data_combined.dtype != eval_dtype:
            table_data_combined = table_data_combined.astype(eval_dtype)
        if mode_nmlz_combined.dtype != eval_dtype:
            mode_nmlz_combined = mode_nmlz_combined.astype(eval_dtype)
        if exterior_mode_nmlz_combined.dtype != eval_dtype:
            exterior_mode_nmlz_combined = exterior_mode_nmlz_combined.astype(
                eval_dtype
            )

        symmetry_maps_host = None
        if reconstruction_kind == "dense":
            symmetry_maps = table0._get_online_symmetry_maps()
            mode_case_scale = symmetry_maps.get("mode_case_scale")
            if mode_case_scale is None:
                mode_case_scale = np.ones(
                    (table0.n_q_points, table0.n_cases),
                    dtype=np.int8,
                )
            if table_entry_scales.dtype != eval_dtype:
                table_entry_scales = table_entry_scales.astype(eval_dtype)
            if mode_case_scale.dtype != eval_dtype:
                mode_case_scale = mode_case_scale.astype(eval_dtype)
            symmetry_maps_host = {
                "mode_qpoint_map": np.asarray(
                    symmetry_maps["mode_qpoint_map"], dtype=np.int32
                ),
                "mode_case_map": np.asarray(
                    symmetry_maps["mode_case_map"], dtype=np.int32
                ),
                "mode_case_scale": np.asarray(mode_case_scale, dtype=eval_dtype),
            }

        table_data_shapes = {
            "n_tables": len(near_field_tables),
            "quad_order": table0.quad_order,
            "n_q_points": table0.n_q_points,
            "n_cases": table0.n_cases,
            "n_table_entries": table_data_combined.shape[1],
            "reconstruction_kind": reconstruction_kind,
        }
        if reconstruction_kind in _ARITHMETIC_RECONSTRUCTION_KINDS:
            table_data_shapes.update(
                {
                    "n_arithmetic_case_orbits": int(
                        reconstruction_info["n_case_orbits"]
                    ),
                }
            )

        representative_entry_count = int(
            reconstruction_info.get(
                "representative_entry_count",
                table_data_combined.shape[1],
            )
        )
        reconstruction_diagnostics = {
            "kind": reconstruction_kind,
            "online_value_bytes": int(table_data_combined.nbytes),
            "representative_value_bytes": int(
                representative_entry_count
                * len(near_field_tables)
                * np.dtype(eval_dtype).itemsize
            ),
            "generated_reconstruction_metadata_bytes": int(
                reconstruction_info["metadata_bytes"]
            ),
            "normalizer_auxiliary_bytes": int(
                mode_nmlz_combined.nbytes + exterior_mode_nmlz_combined.nbytes
            ),
            "value_dense_block_equivalents": float(
                table_data_combined.shape[1] / table0.n_pairs
            ),
            "dense_entry_id_bytes": dense_id_bytes,
            "dense_entry_scale_bytes": dense_scale_bytes,
            "dense_metadata_bytes": int(dense_id_bytes + dense_scale_bytes),
            "generated_metadata_bytes": int(reconstruction_info["metadata_bytes"]),
            "generated_sign_correction_count": int(
                reconstruction_info.get("sign_correction_count", 0)
            ),
            "sign_convention_conflict_count": int(
                reconstruction_info.get("sign_convention_conflict_count", 0)
            ),
            "unused_arithmetic_layout_entries": int(
                reconstruction_info.get("unused_layout_entry_count", 0)
            ),
        }

        def _build_orbit_metadata():
            cached_meta = payload.get("orbit_metadata")
            if cached_meta is not None:
                return cached_meta
            meta = build_grouped_orbit_metadata(
                table0, int(table_data_combined.shape[0]), base, shift
            )
            payload["orbit_metadata"] = meta
            return meta

        def _unpack_orbit_matrix(tlev: int, oid: int) -> np.ndarray:
            cached_full = payload.get("grouped_orbit_matrices")
            if cached_full is not None:
                return cached_full.canonical_matrices[int(tlev), int(oid)]
            meta = _build_orbit_metadata()
            return unpack_single_orbit_matrix(
                table_data_combined,
                meta,
                int(tlev),
                int(oid),
                reconstruction_info,
                table_entry_ids,
                table_entry_scales,
                symmetry_maps_host,
            )

        def _build_grouped_orbit_matrices():
            cached = payload.get("grouped_orbit_matrices")
            if cached is not None:
                return cached
            orbit_data = build_grouped_orbit_matrices(
                table0,
                table_data_combined,
                mode_nmlz_combined,
                exterior_mode_nmlz_combined,
                reconstruction_info,
                table_entry_ids,
                table_entry_scales,
                symmetry_maps_host,
                base,
                shift,
            )
            payload["grouped_orbit_matrices"] = orbit_data
            return orbit_data

        payload = {
            "base": base,
            "shift": shift,
            "table_data_shapes": table_data_shapes,
            "reconstruction_diagnostics": reconstruction_diagnostics,
            "get_orbit_metadata": _build_orbit_metadata,
            "unpack_orbit_matrix": _unpack_orbit_matrix,
            "get_grouped_orbit_matrices": _build_grouped_orbit_matrices,
        }
        self._nearfield_device_payload_cache[cache_key] = payload
        while (
            len(self._nearfield_device_payload_cache)
            > self._nearfield_device_payload_cache_max
        ):
            self._nearfield_device_payload_cache.popitem(last=False)
        return payload

    @staticmethod
    def _build_graded_dense_fold(**kwargs: Any) -> Any:
        """Build a 3D graded-tree dense fold evaluator for plain List 1."""
        from volumential.fmm._list1_graded_fold import GradedDenseFold

        return GradedDenseFold.from_orbit_data(**kwargs)


class _FPNDWranglerBase(
    ExpansionWranglerInterface,
    NearFieldPayloadCacheMixin,
    List4UpsamplingMixin,
):
    """Shared base for Sumpy and FMMLib FPND volume expansion wranglers.

    Centralizes near-field table normalization/validation, List 1 cache
    setup, List 4 upsampling state, and PDE-conforming engine lifecycle hooks
    without colliding with mixin attribute namespaces.
    """

    def _init_nearfield_and_list4(
        self,
        *,
        near_field_table: Any,
        tree: Any,
        traversal: Any,
        queue: Any,
        source_extra_kwargs: dict[str, Any] | None,
        kernel_extra_kwargs: dict[str, Any] | None,
        list1_extra_kwargs: dict[str, Any] | None,
        list4_upsampling: Any,
        assemble_mixed_screened: bool = False,
    ) -> None:
        """Normalize and validate near-field tables, List 1 caches, and List 4 state."""
        self.near_field_table, self.n_tables = normalize_near_field_tables(
            self.tree_indep.target_kernels, near_field_table
        )
        self._init_list4_upsampling(list4_upsampling, tree.dimensions)

        if assemble_mixed_screened:
            self.screened_mixed_split = False
            mixed_tables = assemble_mixed_screened_tables_for_wrangler(
                self, source_extra_kwargs, kernel_extra_kwargs
            )
            if mixed_tables is not None:
                self.near_field_table = mixed_tables
                self.n_tables = {
                    name: len(tables) for name, tables in mixed_tables.items()
                }
                self.screened_mixed_split = True
                list1_extra_kwargs = dict(
                    list1_extra_kwargs or {},
                    infer_kernel_scaling=False,
                    kernel_scaling_code="1.0",
                    kernel_displacement_code="0.0",
                )

        validate_screened_mixed_tables(
            self.near_field_table,
            kernel_extra_kwargs,
            tree,
            traversal,
            queue,
            source_extra_kwargs,
        )

        self.root_table_source_box_extent, self.table_starting_level = (
            validate_near_field_tables(
                self.tree_indep.target_kernels,
                self.near_field_table,
                self.n_tables,
                self.quad_order,
                tree,
            )
        )
        self._init_nearfield_caches(list1_extra_kwargs)

    def _init_pde_conforming(
        self,
        pde_conforming: Any,
        engine_cls: type,
        *,
        backend_label: str,
        was_auto: bool | None = None,
    ) -> None:
        """Resolve *pde_conforming* config and attach *engine_cls* when compatible."""
        from volumential.fmm.pde_conforming.config import (
            normalize_pde_conforming_config,
        )

        self._pde_conforming_arg = pde_conforming
        self._pde_conforming_auto = (
            (pde_conforming == "auto") if was_auto is None else bool(was_auto)
        )
        if pde_conforming == "auto":
            list1_backend = self.list1_extra_kwargs.get("list1_backend", "auto")
            # "auto" compresses from q = 3 in 2D and from q = 4 in 3D. At q = 3
            # in 3D the largest target degree the 27 nodes accept leaves the
            # node error 1.0 to 1.9 times the plain tables', so the default
            # runs the plain tables there; an explicit request still compresses.
            min_auto_q = 4 if int(self.tree.dimensions) == 3 else 3
            self.pde_conforming = (
                normalize_pde_conforming_config(True)
                if list1_backend == "auto" and int(self.quad_order) >= min_auto_q
                else None
            )
        else:
            self.pde_conforming = normalize_pde_conforming_config(pde_conforming)
        self._pde_conforming_engine: Any = None
        self._pde_defer_list1_decode = False
        self._pde_driver_pass_active = False
        self._driver_skip_empty_stage_alloc = False
        self._last_stage_zero = False
        if self.pde_conforming is not None:
            ok, reason = engine_cls.check_compatibility(self)
            #: Why the compressed near field is not in use, ``None`` if it is.
            self.pde_conforming_refusal = None if ok else reason
            if ok:
                self._pde_conforming_engine = engine_cls(self, self.pde_conforming)
                if self._pde_conforming_auto and getattr(
                    self, "near_field_table", None
                ):
                    warnings.warn(
                        f"{backend_label} is projecting the user-supplied "
                        "near_field_table onto a PDE-conforming basis by default "
                        "(pde_conforming='auto'), which assumes a resolved density "
                        "and modifies the supplied table. Pass pde_conforming=False "
                        "to apply the supplied table verbatim (optionally with "
                        "list1_extra_kwargs={'list1_fold': True} for exact dense "
                        "folding), or pass pde_conforming=True to silence this "
                        "warning.",
                        ProjectedNearFieldTableWarning,
                        stacklevel=3,
                    )
            elif not self._pde_conforming_auto:
                logger.info(
                    "pde_conforming requested on %s wrangler but falling back "
                    "to standard path: %s",
                    backend_label,
                    reason,
                )
            if not ok and not self.pde_conforming.allow_fallback:
                raise refuse_near_field_method(
                    "folded_pde" if self.pde_conforming.list1_fold is True else "pde",
                    reason,
                    ("plain",),
                )
            if not ok and self.pde_conforming.list1_fold is True:
                raise List1FoldUnsupportedError(
                    "list1_fold=True, but the PDE-conforming near field does not "
                    f"support this setup: {reason}"
                )

    def near_field_report(self) -> NearFieldReport:
        """Return which near-field method this wrangler uses, why, and its cost."""
        from volumential.fmm.near_field_manager import wrangler_near_field_report

        return wrangler_near_field_report(self)

    def _pde_conforming_active(self) -> bool:
        """Return whether the attached PDE-conforming leaf engine is active."""
        if self._pde_conforming_engine is None:
            return False
        if (
            self._pde_conforming_auto
            and self.list1_extra_kwargs.get("list1_backend", "auto") != "auto"
        ):
            return False
        return bool(self._pde_conforming_engine.ensure_ready())

    @contextmanager
    def fmm_pass_context(
        self,
        *,
        direct_evaluation: bool,
        list1_only: bool,
        n_fields: int,
        check_finite: bool,
        canonical_src_weights: bool = False,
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

        driver_pass_active = not direct_evaluation and not list1_only and n_fields == 1
        engine.clear_transient_state()
        self._pde_driver_pass_active = driver_pass_active
        self._pde_defer_list1_decode = driver_pass_active and not check_finite
        self._pde_canonical_src_weights = driver_pass_active and canonical_src_weights
        try:
            yield
        finally:
            self._driver_skip_empty_stage_alloc = False
            self._pde_driver_pass_active = False
            self._pde_defer_list1_decode = False
            self._pde_canonical_src_weights = False
            engine.clear_transient_state()


__all__ = [
    "MissingNearFieldWarning",
    "NearFieldPayloadCacheMixin",
    "ProjectedNearFieldTableWarning",
    "_FPNDWranglerBase",
]
