# SPDX-License-Identifier: MIT
"""Shared FPND wrangler initialization and PDE-conforming lifecycle helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from typing import Any

from volumential.fmm.driver import ExpansionWranglerInterface
from volumential.fmm.list4 import List4UpsamplingMixin
from volumential.tables.mixed import (
    assemble_mixed_screened_tables_for_wrangler,
    validate_screened_mixed_tables,
)
from volumential.tables.table import (
    NearFieldPayloadCacheMixin,
    normalize_near_field_tables,
    validate_near_field_tables,
)

logger = logging.getLogger(__name__)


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
    ) -> None:
        """Resolve *pde_conforming* config and attach *engine_cls* when compatible."""
        from volumential.fmm.pde_conforming.config import (
            normalize_pde_conforming_config,
        )

        self._pde_conforming_arg = pde_conforming
        self._pde_conforming_auto = pde_conforming == "auto"
        if self._pde_conforming_auto:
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
        if self.pde_conforming is not None:
            ok, reason = engine_cls.check_compatibility(self)
            if ok:
                self._pde_conforming_engine = engine_cls(self, self.pde_conforming)
            elif not self._pde_conforming_auto:
                logger.info(
                    "pde_conforming requested on %s wrangler but falling back "
                    "to standard path: %s",
                    backend_label,
                    reason,
                )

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
        if engine is None:
            yield
            return

        driver_pass_active = not direct_evaluation and not list1_only and n_fields == 1
        engine.clear_transient_state()
        self._pde_driver_pass_active = driver_pass_active
        self._pde_defer_list1_decode = driver_pass_active and not check_finite
        self._pde_canonical_src_weights = driver_pass_active and canonical_src_weights
        try:
            yield
        finally:
            self._pde_driver_pass_active = False
            self._pde_defer_list1_decode = False
            self._pde_canonical_src_weights = False
            engine.clear_transient_state()


__all__ = ["_FPNDWranglerBase"]
